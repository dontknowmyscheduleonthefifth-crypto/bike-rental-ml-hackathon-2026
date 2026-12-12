"""Reproducible scikit-learn training and inference for the bike-rental case."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from threadpoolctl import threadpool_limits

SEED = 42
TARGET = "Количество аренд"
DAY = "День наблюдения"
HOUR = "Час"
WEEK = "День недели"
SEASON = "Сезон"
HOLIDAY = "Праздничный день"
OPEN = "Работа велопроката"
SEASONS = ("Зима", "Весна", "Лето", "Осень")
WEEKDAYS = ("Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье")
FLAGS = ("Нет", "Да")
WEATHER = {
    "Температура воздуха, °C": ("temp", -60, 60),
    "Влажность, %": ("humidity", 0, 100),
    "Скорость ветра, м/с": ("wind", 0, 40),
    "Видимость, м": ("visibility", 0, 20000),
    "Температура точки росы, °C": ("dew", -70, 60),
    "Солнечная радиация, МДж/м²": ("solar", 0, 10),
    "Количество осадков, мм": ("rain", 0, 200),
    "Высота снежного покрова, см": ("snow", 0, 100),
}
TEMP_K = "Температура воздуха, К"
WIND_KPH = "Скорость ветра, км/ч"
WEATHER_FEATURES = [value[0] for value in WEATHER.values()]
KEYS = ["day", "hour"]


def numbers(df, field, lo, hi):
    parsed = pd.to_numeric(df[field], errors="coerce")
    return parsed.where(parsed.between(lo, hi))


def normalize(raw, training=False):
    """Same weather/category transformations for train, test and requests."""
    f = pd.DataFrame(index=raw.index)
    f["day"] = numbers(raw, DAY, 1, 365)
    f["hour"] = numbers(raw, HOUR, 0, 23)
    if f["day"].isna().any() or (f["day"] % 1 != 0).any():
        raise ValueError(f"{DAY}: expected an integer from 1 to 365")
    valid_hour = f["hour"].notna() & (f["hour"] % 1 == 0)
    if not training and not valid_hour.all():
        raise ValueError(f"{HOUR}: expected an integer from 0 to 23")
    f = f.loc[valid_hour].copy()
    f[KEYS] = f[KEYS].astype(int)
    raw = raw.loc[f.index]
    for field, column, values in ((SEASON, "season", SEASONS), (WEEK, "weekday", WEEKDAYS),
                                  (HOLIDAY, "holiday", FLAGS), (OPEN, "open", FLAGS)):
        f[column] = raw[field].map({name: i for i, name in enumerate(values)})
        if f[column].isna().any():
            raise ValueError(f"Unknown category: {field}")
    f["day_off"] = ((f["weekday"] >= 5) | (f["holiday"] == 1)).astype(int)
    for field, (column, low, high) in WEATHER.items():
        f[column] = numbers(raw, field, low, high)
    kelvin = numbers(raw, TEMP_K, 213.15, 333.15)
    wind_kph = numbers(raw, WIND_KPH, 0, 144)
    f["temp"] = (kelvin - 273.15).round(1).fillna(f["temp"])
    f["wind"] = (wind_kph / 3.6).round(1).fillna(f["wind"])
    if "id" in raw:
        f["id"] = raw["id"].astype(str)
    if not training:
        if f.duplicated(KEYS).any():
            raise ValueError("Repeated day/hour in prediction inputs")
        return f.reset_index(drop=True)
    y = pd.to_numeric(raw[TARGET], errors="coerce")
    if y.isna().any() or (y < 0).any() or (y % 1 != 0).any():
        raise ValueError("Training labels must be nonnegative integers")
    f["rentals"] = y.astype(int)
    sizes = f.groupby(KEYS)["rentals"].nunique()
    if sizes.gt(1).any():
        raise ValueError("Conflicting targets for the same day/hour")
    f["valid_weather"] = f[WEATHER_FEATURES].notna().sum(axis=1)
    f = f.sort_values(["valid_weather", "id"], ascending=[False, True])
    return f.drop(columns="valid_weather").groupby(KEYS, as_index=False, sort=True).first()


def read_inputs(data_dir):
    raw_train = pd.read_csv(data_dir / "train.csv", dtype={"id": str}, encoding="utf-8-sig")
    raw_test = pd.read_csv(data_dir / "test.csv", dtype={"id": str}, encoding="utf-8-sig")
    template = pd.read_csv(data_dir / "sample_submission.csv", dtype={"id": str}, encoding="utf-8-sig")
    if list(template.columns) != ["id", TARGET]:
        raise ValueError("Unexpected submission headers")
    for frame in (raw_train, raw_test, template):
        if not frame["id"].str.fullmatch("[0-9]+").fillna(False).all() or not frame["id"].is_unique:
            raise ValueError("Invalid id or duplicate id")
    if set(template["id"]) != set(raw_test["id"]) or set(raw_train["id"]) & set(raw_test["id"]):
        raise ValueError("IDs do not match expected partitions")
    train, test = normalize(raw_train, training=True), normalize(raw_test)
    if set(train["day"]) & set(test["day"]):
        raise ValueError("Training and test observation days must not overlap")
    if not train.loc[train["open"].eq(0), "rentals"].eq(0).all():
        raise ValueError("Closed hours have nonzero targets in training")
    return raw_train, raw_test, train, test, template


def calendar_estimates(part, queries):
    """Fit smoothed demand aggregates using only a labeled training partition.

    Full output covers all year/day-off/hour combinations. All same-day labels
    are omitted, including when generating features for training rows. No raw
    records are needed in the saved model; only seasonally smoothed means.
    """
    day_idx = np.arange(1, 366)
    distance = np.abs(day_idx[:, None] - day_idx)
    circ_distance = np.minimum(distance, 365 - distance)
    result = np.full((365, 2, 24, 4), np.nan, dtype=np.float32)
    open_part = part.loc[part["open"].eq(1)]
    for hour in range(24):
        hourly = open_part.loc[open_part["hour"].eq(hour)]
        for day_off in (0, 1):
            subset = hourly.loc[hourly["day_off"].eq(day_off)]
            dates = subset["day"].to_numpy(dtype=int) - 1
            targets = subset["rentals"].to_numpy(dtype=float)
            if not len(dates):
                continue
            for i, width in enumerate((7, 14, 30, 55)):
                d = (distance if width < 30 else circ_distance)[:, dates]
                w = np.exp(-.5 * (d / width) ** 2)
                w[(d == 0) | (d > width * 3)] = 0
                total = w.sum(axis=1)
                result[:, day_off, hour, i] = np.divide(
                    w @ targets, total, out=np.full(365, np.nan), where=total > 0)
    return result


def feature_table(frame, aggregates, full=True):
    data = frame.copy()
    X = data[["day", "hour", "season", "weekday", "holiday", "day_off", *WEATHER_FEATURES]].copy()
    for col, period in (("hour", 24), ("day", 365)):
        angle = data[col] * (2 * np.pi / period)
        X[f"{col}_sin"], X[f"{col}_cos"] = np.sin(angle), np.cos(angle)
    X["temp_minus_dew"] = X["temp"] - X["dew"]
    for field in ("rain", "snow"):
        X[f"{field}_positive"] = X[field].gt(0).where(X[field].notna()).astype(float)
    arr = aggregates[data["day"].to_numpy(dtype=int)-1,
                     data["day_off"].to_numpy(dtype=int), data["hour"].to_numpy(dtype=int)]
    for i, width in enumerate((7, 14, 30, 55)):
        X[f"demand_smooth_{width}d"] = arr[:, i]
    if full:
        groups = data.groupby("day")
        for field in ("temp", "humidity", "solar", "rain"):
            X[f"day_{field}_mean"] = groups[field].transform("mean")
        for op in ("min", "max"):
            X[f"day_temp_{op}"] = groups["temp"].transform(op)
        X["day_rain_total"] = groups["rain"].transform("sum", min_count=1)
        lookup = data.set_index(KEYS)
        for offset in (-2, -1, 1, 2):
            keys = pd.MultiIndex.from_arrays([data["day"], data["hour"] + offset], names=KEYS)
            neighbor = lookup[["temp", "solar", "rain"]].reindex(keys)
            for field in ("temp", "solar", "rain"):
                X[f"{field}_offset_{offset}"] = neighbor[field].to_numpy()
    return X.astype(float)


def calendar_baseline(training, evaluation):
    op = training.loc[training["open"].eq(1)]
    medians = op.groupby(["season", "hour", "day_off"])["rentals"].median()
    keys = pd.MultiIndex.from_frame(evaluation[["season", "hour", "day_off"]])
    primary = medians.reindex(keys).to_numpy()
    by_hour = evaluation["hour"].map(op.groupby("hour")["rentals"].median()).fillna(op["rentals"].median())
    return np.where(evaluation["open"].eq(0), 0, np.where(np.isnan(primary), by_hour, primary))


CONFIGS = {
    "hgb_l1_context": (True, "absolute_error", 600, 20, .06, False),
    "hgb_l2_sqrt_context": (True, "squared_error", 600, 24, .05, True),
    "hgb_l2_context": (True, "squared_error", 550, 24, .055, False),
    "hgb_l1_hourly": (False, "absolute_error", 550, 20, .065, False),
}
FULL_NAMES = [name for name, cfg in CONFIGS.items() if cfg[0]]
ENSEMBLE = "context_ensemble"
HOURLY = "hgb_l1_hourly"


def fit_model(name, features, train):
    _, loss, niter, leaves, rate, sqrt_target = CONFIGS[name]
    mask = train["open"].eq(1)
    y = train.loc[mask, "rentals"]
    estimator = HistGradientBoostingRegressor(
        loss=loss, max_iter=niter, max_leaf_nodes=leaves, min_samples_leaf=20,
        learning_rate=rate, l2_regularization=1.5, early_stopping=False, random_state=SEED)
    with threadpool_limits(limits=1):
        estimator.fit(features.loc[mask], np.sqrt(y) if sqrt_target else y)
    return estimator


def forecast_one(name, model, features, observations):
    prediction = np.zeros(len(observations))
    open_mask = observations["open"].eq(1).to_numpy()
    if open_mask.any():
        with threadpool_limits(limits=1):
            values = np.maximum(0, model.predict(features.loc[open_mask]))
        prediction[open_mask] = values**2 if CONFIGS[name][-1] else values
    return prediction


def fold_assignment(train, n=5):
    days = train[["day", "season"]].drop_duplicates()
    if not days["day"].is_unique:
        raise ValueError("Season differs within an observation day")
    rng = np.random.default_rng(SEED)
    folds = {}
    for _, group in days.groupby("season"):
        for i, day in enumerate(rng.permutation(group["day"].to_numpy())):
            folds[day] = i % n
    return train["day"].map(folds).to_numpy()


def cross_validate(train, n=5):
    labels = train["rentals"].to_numpy()
    names = ["calendar_median", *CONFIGS, ENSEMBLE]
    oof = {name: np.full(len(train), np.nan) for name in names}
    folds = fold_assignment(train, n)
    fold_rows = []
    for fold in range(n):
        select = folds == fold
        fit, hold = train.loc[~select].reset_index(drop=True), train.loc[select].reset_index(drop=True)
        assert not set(fit["day"]) & set(hold["day"])
        aggregate = calendar_estimates(fit, None)
        feature_fit = {full: feature_table(fit, aggregate, full) for full in (True, False)}
        feature_hold = {full: feature_table(hold, aggregate, full) for full in (True, False)}
        oof["calendar_median"][select] = calendar_baseline(fit, hold)
        for name, cfg in CONFIGS.items():
            estimator = fit_model(name, feature_fit[cfg[0]], fit)
            oof[name][select] = forecast_one(name, estimator, feature_hold[cfg[0]], hold)
        oof[ENSEMBLE][select] = np.mean([oof[name][select] for name in FULL_NAMES], axis=0)
        row = {name: float(mean_absolute_error(labels[select], p[select])) for name, p in oof.items()}
        fold_rows.append(row)
        print(f"Fold {fold+1}: {row}", flush=True)
    scores = {name: float(mean_absolute_error(labels, p)) for name, p in oof.items()}
    # A full-day entrant is selected by CV. Keep an hourly estimator for requests without context.
    best = min([*FULL_NAMES, ENSEMBLE], key=scores.get)
    return scores, fold_rows, best, oof


def train_bundle(train, winner):
    aggregates = calendar_estimates(train, None)
    names = [*(FULL_NAMES if winner == ENSEMBLE else [winner]), HOURLY]
    tables = {full: feature_table(train, aggregates, full) for full in (True, False)}
    models = {name: fit_model(name, tables[CONFIGS[name][0]], train) for name in names}
    return {"format": 1, "seed": SEED, "winner": winner, "aggregates": aggregates, "models": models}


def predict_observations(bundle, observations, full=True):
    if bundle.get("format") != 1:
        raise ValueError("Unsupported model bundle format")
    names = ([*(FULL_NAMES if bundle["winner"] == ENSEMBLE else [bundle["winner"]])]
             if full else [HOURLY])
    full_features = feature_table(observations, bundle["aggregates"], full)
    predictions = [forecast_one(name, bundle["models"][name], full_features, observations) for name in names]
    return np.mean(predictions, axis=0)


def write_outputs(output, bundle, test, template, scores, folds):
    output.mkdir(parents=True, exist_ok=True)
    predicted = pd.Series(predict_observations(bundle, test), index=test["id"])
    result = template[["id"]].assign(**{TARGET: template["id"].map(predicted)})
    if len(result) != len(test) or not np.isfinite(result[TARGET]).all() or (result[TARGET] < 0).any():
        raise ValueError("Invalid prediction output")
    result.to_csv(output / "submission_python.csv", index=False, encoding="utf-8", float_format="%.8f")
    joblib.dump(bundle, output / "bike_model.joblib", compress=3)
    report = {"seed": SEED, "winner": bundle["winner"], "rows": len(result),
              "validation_mae": scores, "fold_mae": folds}
    (output / "bike_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return result, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Data"))
    parser.add_argument("--output", type=Path, default=Path("bike_python_output"))
    args = parser.parse_args()
    _, _, train, test, template = read_inputs(args.data)
    scores, folds, winner, _ = cross_validate(train)
    bundle = train_bundle(train, winner)
    _, report = write_outputs(args.output, bundle, test, template, scores, folds)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
