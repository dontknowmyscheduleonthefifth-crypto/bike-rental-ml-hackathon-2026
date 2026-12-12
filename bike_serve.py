"""Loopback HTTP demo: forecast one hour or a complete day."""
import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import joblib
import pandas as pd

from bike_pipeline import (
    DAY, FLAGS, HOLIDAY, HOUR, OPEN, SEASON, SEASONS, TEMP_K, WEATHER, WEEK, WEEKDAYS,
    WIND_KPH, normalize, predict_observations,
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
        raise ValueError("An observation must be an object")
    missing, extra = REQUIRED - row.keys(), row.keys() - REQUIRED - RANGES.keys()
    if missing:
        raise ValueError("Missing fields: " + ", ".join(sorted(missing)))
    if extra:
        raise ValueError("Unexpected fields: " + ", ".join(sorted(extra)))
    for field, low, high in ((DAY, 1, 365), (HOUR, 0, 23)):
        if type(row[field]) is not int or not low <= row[field] <= high:
            raise ValueError(f"{field}: must be an integer from {low} to {high}")
    for field, choices in CATEGORIES.items():
        if row[field] not in choices:
            raise ValueError(f"{field}: expected one of {', '.join(choices)}")
    parsed = row.copy()
    for field, (low, high) in RANGES.items():
        value = row.get(field)
        if value is not None and (type(value) not in (int, float)
                                  or not low <= value <= high or not math.isfinite(value)):
            raise ValueError(f"{field}: must be a number from {low} to {high}, or null")
        parsed[field] = value
    return parsed


def make_handler(bundle):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, payload):
            content = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"status": "ok", "model": bundle["winner"], "unit": UNIT})
            elif self.path == "/schema":
                self.send_json(200, {"required": sorted(REQUIRED), "categories": CATEGORIES,
                                     "ranges": {DAY: [1, 365], HOUR: [0, 23], **RANGES},
                                     "weather_optional": True, "unit": UNIT,
                                     "request": "send one observation, or {hours: [24 hourly observations for one day]}"})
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
                    if any(len({row[field] for row in rows}) != 1
                           for field in (DAY, SEASON, WEEK, HOLIDAY)):
                        raise ValueError("Daily context needs a single consistent day")
                else:
                    rows = [check_row(doc)]
                frame = normalize(pd.DataFrame(rows))
                predictions = predict_observations(bundle, frame, full=full)
                out = [{"hour": row[HOUR], "prediction": round(float(pred), 2), "unit": UNIT}
                       for row, pred in zip(rows, predictions)]
                self.send_json(200, {"predictions": out, "mode": "full_day" if full else "single_hour"})
            except (ValueError, OverflowError) as error:
                self.send_json(400, {"error": str(error)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("bike_model.joblib"))
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    # joblib files can execute code on load; only use this project's trusted artifact.
    bundle = joblib.load(args.model)
    if bundle.get("format") != 1:
        raise ValueError("Unsupported model bundle format")
    with HTTPServer(("127.0.0.1", args.port), make_handler(bundle)) as server:
        print(f"http://127.0.0.1:{args.port}/schema", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
