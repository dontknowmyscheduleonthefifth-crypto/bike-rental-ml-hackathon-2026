"""Loopback HTTP demo: forecast one hour or a complete day."""

import argparse
import json
import math
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd
from bike_pipeline import (
    DAY,
    FLAGS,
    HOLIDAY,
    HOUR,
    OPEN,
    SEASON,
    SEASONS,
    TEMP_K,
    WEATHER,
    WEEK,
    WEEKDAYS,
    WIND_KPH,
    load_bundle,
    normalize,
    predict_observations,
)

MAX_BODY = 65_536
RANGES = {name: (low, high) for name, (_, low, high) in WEATHER.items()}
RANGES.update({TEMP_K: (213.15, 333.15), WIND_KPH: (0, 144)})
CATEGORIES = {SEASON: SEASONS, WEEK: WEEKDAYS, HOLIDAY: FLAGS, OPEN: FLAGS}
REQUIRED = {DAY, HOUR, *CATEGORIES}
UNIT = "аренд в час"


def strict_json(value):
    raise ValueError(f"{value} is not valid JSON")


def check_row(row):
    if not isinstance(row, dict):
        raise TypeError("Ожидается объект с признаками одного часа")
    missing, extra = REQUIRED - row.keys(), row.keys() - REQUIRED - RANGES.keys()
    if missing:
        raise ValueError("Missing fields: " + ", ".join(sorted(missing)))
    if extra:
        raise ValueError("Unexpected fields: " + ", ".join(sorted(extra)))
    for field, low, high in ((DAY, 1, 365), (HOUR, 0, 23)):
        if type(row[field]) is not int or not low <= row[field] <= high:
            raise ValueError(f"{field}: нужно целое число от {low} до {high}")
    for field, choices in CATEGORIES.items():
        if row[field] not in choices:
            raise ValueError(f"{field}: expected one of {', '.join(choices)}")
    parsed = row.copy()
    for field, (low, high) in RANGES.items():
        value = row.get(field)
        if value is not None and (
            type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value)
        ):
            raise ValueError(f"{field}: допустимы числа от {low} до {high} или null")
        parsed[field] = value
    for first, second, factor, shift in [
        ("Температура воздуха, °C", TEMP_K, 1, 273.15),
        ("Скорость ветра, м/с", WIND_KPH, 3.6, 0),
    ]:
        if (
            parsed[first] is not None
            and parsed[second] is not None
            and abs(parsed[first] * factor + shift - parsed[second]) > 0.2
        ):
            raise ValueError(f"Проверьте единицы измерения: {first} и {second}")
    return parsed


def make_handler(bundle, data=None):
    page = Path(__file__).with_name("index.html").read_bytes()
    demos = {}
    if data is not None and (data / "test.csv").is_file():
        source = pd.read_csv(data / "test.csv", encoding="utf-8-sig")
        for day, group in source.groupby(DAY):
            demos[int(day)] = group.drop(columns="id").sort_values(HOUR).to_dict("records")

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, payload):
            content = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            elif self.path == "/days":
                self.send_json(200, {"days": sorted(demos)})
            elif (
                self.path.startswith("/days/") and self.path[6:].isdecimal() and len(self.path) <= 9
            ):
                day = int(self.path[6:])
                if day in demos:
                    self.send_json(200, {"hours": demos[day]})
                else:
                    self.send_json(404, {"error": "Такого тестового дня нет"})
            elif self.path == "/health":
                self.send_json(200, {"status": "ok", "model": bundle["winner"], "unit": UNIT})
            elif self.path == "/schema":
                self.send_json(
                    200,
                    {
                        "required": sorted(REQUIRED),
                        "categories": CATEGORIES,
                        "ranges": {DAY: [1, 365], HOUR: [0, 23], **RANGES},
                        "weather_optional": True,
                        "unit": UNIT,
                        "request": "send one observation, or {hours: [24 hourly observations for one day]}",
                    },
                )
            else:
                self.send_json(404, {"error": "Use GET /health, GET /schema or POST /predict"})

        def do_POST(self):
            if self.path != "/predict":
                self.send_json(404, {"error": "Use POST /predict"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= MAX_BODY:
                    raise ValueError(f"Content-Length must be 1..{MAX_BODY}")
                doc = json.loads(self.rfile.read(size).decode("utf-8"), parse_constant=strict_json)
                full = isinstance(doc, dict) and set(doc) == {"hours"}
                if full:
                    if not isinstance(doc["hours"], list) or len(doc["hours"]) != 24:
                        raise ValueError("Provide 24 distinct hours for daily context")
                    rows = [check_row(row) for row in doc["hours"]]
                    if {row[HOUR] for row in rows} != set(range(24)):
                        raise ValueError("Daily context needs each hour 0..23 exactly once")
                    if any(
                        len({row[field] for row in rows}) != 1
                        for field in (DAY, SEASON, WEEK, HOLIDAY)
                    ):
                        raise ValueError("Daily context needs a single consistent day")
                else:
                    rows = [check_row(doc)]
                frame = normalize(pd.DataFrame(rows))
                predictions = predict_observations(bundle, frame, full=full)
                out = [
                    {"hour": row[HOUR], "prediction": round(float(pred), 6), "unit": UNIT}
                    for row, pred in zip(rows, predictions)
                ]
                self.send_json(
                    200, {"predictions": out, "mode": "full_day" if full else "single_hour"}
                )
            except (TypeError, ValueError, OverflowError, RecursionError) as error:
                self.send_json(400, {"error": str(error)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("model"))
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--data", type=Path, default=Path("Data"))
    parser.add_argument("--browser", action="store_true", help="Открыть форму после запуска")
    args = parser.parse_args()
    bundle = load_bundle(args.model)
    with HTTPServer(("127.0.0.1", args.port), make_handler(bundle, args.data)) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if args.browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Сервис остановлен")


if __name__ == "__main__":
    main()
