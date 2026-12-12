"""Проверки на исходных CSV и сохранённой модели. Запуск из корня проекта."""

import json
import os
import threading
import unittest
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path

import bike_pipeline as bp
import factors
import night
import numpy as np
import pandas as pd
from bike_serve import make_handler

DATA = Path("Data")
OUTPUT = Path(os.environ.get("BIKE_OUTPUT", "."))


class BikeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.raw_test, cls.train, cls.test, cls.template = bp.read_inputs(DATA)
        cls.bundle = bp.load_bundle(OUTPUT / "model")
        cls.result = pd.read_csv(OUTPUT / "submission.csv", dtype={"id": str})
        cls.example = json.loads(Path("bike_example.json").read_text(encoding="utf-8"))
        handler = make_handler(cls.bundle, DATA)
        handler.log_message = lambda *args: None
        cls.server = HTTPServer(("127.0.0.1", 0), handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def call(self, path, body=None, status=200):
        client = HTTPConnection(*self.server.server_address, timeout=30)
        try:
            if body is None:
                client.request("GET", path)
            else:
                client.request(
                    "POST",
                    path,
                    json.dumps(body).encode("utf-8"),
                    {"Content-Type": "application/json"},
                )
            response = client.getresponse()
            raw = response.read().decode("utf-8")
            self.assertEqual(response.status, status, raw[:200])
            return json.loads(raw) if path != "/" else raw
        finally:
            client.close()

    def test_cleaning(self):
        self.assertEqual((len(self.raw), len(self.train), len(self.test)), (7870, 7440, 1320))
        self.assertFalse(self.train.duplicated(bp.KEYS).any())
        self.assertFalse(self.train[bp.WEATHER_FEATURES].isna().any().any())
        self.assertEqual(int(self.train.open.eq(0).sum()), 247)
        self.assertEqual(int(self.test.open.eq(0).sum()), 48)
        self.assertTrue(self.train.loc[self.train.open.eq(0), "rentals"].eq(0).all())

    def test_restore_units_and_reject_conflicts(self):
        row = self.raw.iloc[[0]].copy()
        row["Температура воздуха, °C"] = 999
        row["Скорость ветра, м/с"] = -5
        a = bp.normalize(row, training=True).iloc[0]
        self.assertAlmostEqual(a.temp, 7.5)
        self.assertAlmostEqual(a.wind, 2.7)
        conflict = pd.concat([row, row], ignore_index=True)
        conflict.loc[1, bp.TARGET] += 1
        with self.assertRaises(ValueError):
            bp.normalize(conflict, training=True)

    def test_folds(self):
        f = bp.fold_assignment(self.train)
        self.assertEqual(set(f), set(range(5)))
        self.assertTrue(self.train.assign(fold=f).groupby("day").fold.nunique().eq(1).all())
        self.assertTrue(set(self.train.day).isdisjoint(self.test.day))

    def test_own_target_excluded_from_all_features(self):
        day = 120
        a = self.train
        b = a.copy()
        q = a.day.eq(day)
        self.assertEqual(int(q.sum()), 24)
        b.loc[q, "rentals"] += 10000
        b.loc[q, "id"] = "unused"
        prof1, prof2 = bp.profiles_for(a), bp.profiles_for(b)
        for key in prof1:
            np.testing.assert_allclose(prof1[key][day - 1], prof2[key][day - 1], equal_nan=True)
        for context in {s.context for s in bp.CONFIGS.values()}:
            x = bp.design(a[q], prof1, context)
            z = bp.design(b[q], prof2, context)
            if isinstance(x, tuple):
                for left, right in zip(x, z):
                    np.testing.assert_allclose(left, right, equal_nan=True)
            elif isinstance(x, np.ndarray):
                np.testing.assert_allclose(x, z, equal_nan=True)
            else:
                self.assertTrue({"id", "rentals"}.isdisjoint(x.columns))
                pd.testing.assert_frame_equal(x, z)

    def test_missing_neighbors_fall_back_to_ensemble(self):
        state = self.bundle["refinement"]
        rows = self.test.reset_index(drop=True)
        known = set(self.train.day)
        saved = set(state["boundary"][:, 0])
        self.assertEqual(known, saved)
        self.assertFalse(saved.intersection(rows.day))
        pose = np.full(len(rows), 123.0)
        adjusted = night.adjust(state, rows, pose)
        neighbor = rows.day + np.where(rows.hour == 23, 1, -1)
        missing = rows.hour.isin(night.HOURS) & ~neighbor.isin(known)
        self.assertTrue(missing.any())
        np.testing.assert_array_equal(adjusted[missing], pose[missing])
        outside = ~rows.hour.isin(night.HOURS) | rows.open.eq(0)
        np.testing.assert_array_equal(adjusted[outside], pose[outside])
        self.assertTrue(np.any(adjusted != pose))

    def test_reference_solar_radiation_excludes_current_day(self):
        day = 120
        different = self.train.copy()
        different.loc[different.day == day, "solar"] = 9999
        a = factors.sky_table(self.train)
        b = factors.sky_table(different)
        np.testing.assert_array_equal(a[day - 1], b[day - 1])
        self.assertTrue(np.any(a != b))

    def test_all_final_mixes(self):
        for name in bp.MIXES:
            expected = Path("variants", name.upper() + ".csv").read_bytes()
            fitted = {**self.bundle, "winner": name}
            self.assertEqual(
                expected, bp.csv_bytes(bp.make_submission(fitted, self.test, self.template))
            )

    def test_submission_and_shuffled_test(self):
        bp.check_submission(self.result, self.test, self.template)
        ordered = bp.make_submission(
            self.bundle, self.test.sample(frac=1, random_state=8), self.template
        )
        self.assertEqual(bp.csv_bytes(ordered), (OUTPUT / "submission.csv").read_bytes())

    def test_reject_bad_outputs(self):
        for val in (-1, np.nan, np.inf):
            bad = self.result.copy()
            bad.loc[0, bp.TARGET] = val
            with self.assertRaises(ValueError):
                bp.check_submission(bad, self.test, self.template)
        with self.assertRaises(ValueError):
            bp.check_submission(self.result.iloc[::-1], self.test, self.template)
        repeated = self.template.copy()
        repeated.loc[0, "id"] = repeated.loc[1, "id"]
        with self.assertRaises(ValueError):
            bp.make_submission(self.bundle, self.test, repeated)

    def test_one_hour_and_closure(self):
        self.assertIn("Прогноз спроса", self.call("/"))
        self.assertEqual(self.call("/health")["status"], "ok")
        self.assertIn(bp.HOUR, self.call("/schema")["required"])
        pred = self.call("/predict", self.example)["predictions"][0]
        self.assertGreater(pred["prediction"], 0)
        self.assertEqual(pred["unit"], "аренд в час")
        closed = self.call("/predict", {**self.example, bp.OPEN: "Нет"})
        self.assertEqual(closed["predictions"][0]["prediction"], 0)

    def test_reject_bad_input(self):
        for row in (
            [],
            {},
            {bp.HOUR: True},
            {bp.HOUR: 24},
            {bp.DAY: 0},
            {bp.SEASON: "Зима"},
            {bp.WEEK: "Среда"},
            {"Влажность, %": 101},
            {"Скорость ветра, м/с": -1},
            {bp.TEMP_K: 300},
            {bp.TARGET: 1},
            {"id": 42},
        ):
            body = {**self.example, **row} if row else row
            self.call("/predict", body, 400)
        day = self.call("/days/145")["hours"]
        for invalid in [day[:-1], day[:-1] + day[:1], day[:-1] + [{**day[-1], bp.DAY: 144}]]:
            self.call("/predict", {"hours": invalid}, 400)
        self.call("/unknown", status=404)

    def test_all_55_days_match_csv_via_http(self):
        ids = self.test.set_index(["day", "hour"]).id
        expected = self.result.set_index("id")[bp.TARGET]
        seen = set()
        for d in self.call("/days")["days"]:
            rows = self.call(f"/days/{d}")["hours"]
            response = self.call("/predict", {"hours": rows[::-1]})
            self.assertEqual(response["mode"], "full_day")
            for pred in response["predictions"]:
                row_id = ids.loc[(d, pred["hour"])]
                self.assertEqual(pred["prediction"], expected[row_id])
                seen.add(row_id)
        self.assertEqual(seen, set(self.template.id))


if __name__ == "__main__":
    unittest.main()
