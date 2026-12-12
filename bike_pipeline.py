"""Прогноз аренд. Один путь от исходных CSV до модели, сервиса и submission.csv."""

import argparse
import gzip
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import commute
import drift
import kernel_model
import lightgbm as lgb
import neural
import numpy as np
import pandas as pd
import refinement
import weather_net
from catboost import CatBoostRegressor


def mae(y, pred):
    return float(np.mean(np.abs(y - pred)))


SEED = 42
LGB_SEED = 2026
ROWS = 1320
MODEL_VERSION = 7
FINAL = "v4_nn30"
MIXES = {"v4": 0.0, "v4_nn20": 0.2, "v4_nn30": 0.3}
NETWORK_SEED = 1511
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
    required = {DAY, HOUR, SEASON, WEEK, HOLIDAY, OPEN, *WEATHER, TEMP_K, WIND_KPH}
    if training:
        required.add(TARGET)
    if missing := required - set(raw.columns):
        raise ValueError(f"Нет столбцов: {sorted(missing)}")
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
    for field, column, values in (
        (SEASON, "season", SEASONS),
        (WEEK, "weekday", WEEKDAYS),
        (HOLIDAY, "holiday", FLAGS),
        (OPEN, "open", FLAGS),
    ):
        f[column] = raw[field].map({name: i for i, name in enumerate(values)})
        if f[column].isna().any():
            raise ValueError(f"Unknown category: {field}")
    # В календаре организаторов день 1 — пятница, границы сезонов видны в самих CSV.
    expected_season = np.searchsorted([90, 182, 274], f.day, side="left")
    if (f.weekday != (f.day + 3) % 7).any() or (f.season != expected_season).any():
        raise ValueError("День недели или сезон не соответствует номеру дня")
    if f.groupby("day")["holiday"].nunique().gt(1).any():
        raise ValueError("Признак праздника меняется внутри дня")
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
    repeated = f.groupby(KEYS)[["rentals", "open"]].nunique()
    if repeated.gt(1).any().any():
        raise ValueError("У повторов одного часа разные цели или статусы работы")
    f["valid_weather"] = f[WEATHER_FEATURES].notna().sum(axis=1)
    # id не влияет ни на отбор строк, ни на признаки. Стабильный порядок при равенстве.
    f = f.sort_values("valid_weather", ascending=False, kind="stable")
    return f.drop(columns="valid_weather").groupby(KEYS, as_index=False, sort=True).first()


def read_inputs(data_dir):
    raw_train = pd.read_csv(data_dir / "train.csv", dtype={"id": str}, encoding="utf-8-sig")
    raw_test = pd.read_csv(data_dir / "test.csv", dtype={"id": str}, encoding="utf-8-sig")
    template = pd.read_csv(
        data_dir / "sample_submission.csv", dtype={"id": str}, encoding="utf-8-sig"
    )
    if list(template.columns) != ["id", TARGET]:
        raise ValueError("Unexpected submission headers")
    for frame in (raw_train, raw_test, template):
        if not frame["id"].str.fullmatch("[0-9]+").fillna(False).all() or not frame["id"].is_unique:
            raise ValueError("Invalid id or duplicate id")
    if set(template["id"]) != set(raw_test["id"]) or set(raw_train["id"]) & set(raw_test["id"]):
        raise ValueError("IDs do not match expected partitions")
    if TARGET in raw_test:
        raise ValueError("В test.csv не должно быть целевого столбца")
    train, test = normalize(raw_train, training=True), normalize(raw_test)
    for part, count in [(train, 310), (test, 55)]:
        if len(part) != count * 24 or not part.groupby("day").size().eq(24).all():
            raise ValueError(f"Ожидалось полных суток: {count}")
    if set(train["day"]) & set(test["day"]):
        raise ValueError("Training and test observation days must not overlap")
    if not train.loc[train["open"].eq(0), "rentals"].eq(0).all():
        raise ValueError("Closed hours have nonzero targets in training")
    return raw_train, raw_test, train, test, template


def calendar_estimates(part):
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
                w = np.exp(-0.5 * (d / width) ** 2)
                w[(d == 0) | (d > width * 3)] = 0
                total = w.sum(axis=1)
                result[:, day_off, hour, i] = np.divide(
                    (w * targets).sum(axis=1), total, out=np.full(365, np.nan), where=total > 0
                )
    return result


def feature_table(frame, aggregates, full=True):
    data = frame.drop(columns=["rentals", "id", "open"], errors="ignore")
    X = data[["day", "hour", "season", "weekday", "holiday", "day_off", *WEATHER_FEATURES]].copy()
    for col, period in (("hour", 24), ("day", 365)):
        angle = data[col] * (2 * np.pi / period)
        X[f"{col}_sin"], X[f"{col}_cos"] = np.sin(angle), np.cos(angle)
    X["temp_minus_dew"] = X["temp"] - X["dew"]
    for field in ("rain", "snow"):
        X[f"{field}_positive"] = X[field].gt(0).where(X[field].notna()).astype(float)
    arr = aggregates[
        data["day"].to_numpy(dtype=int) - 1,
        data["day_off"].to_numpy(dtype=int),
        data["hour"].to_numpy(dtype=int),
    ]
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
    by_hour = (
        evaluation["hour"]
        .map(op.groupby("hour")["rentals"].median())
        .fillna(op["rentals"].median())
    )
    return np.where(evaluation["open"].eq(0), 0, np.where(np.isnan(primary), by_hour, primary))


def day_hash(day):
    """Тот же порядок, что у DayHash в Program.cs (арифметика uint32)."""
    x = int(day) + 2026
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return x ^ (x >> 16)


def fold_assignment(train, n=5):
    days = train[["day", "season"]].drop_duplicates()
    if not days["day"].is_unique:
        raise ValueError("Season differs within an observation day")
    folds = {}
    for _, group in days.groupby("season"):
        ordered = sorted(group["day"], key=lambda d: (day_hash(d), d))
        for i, day in enumerate(ordered):
            folds[day] = i % n
    return train["day"].map(folds).to_numpy()


def dry_profiles(part):
    """Typical open-hour demand by day type. Ignore same-day labels and wet rides."""
    dry = part.loc[part.open.eq(1) & part.rain.eq(0) & part.humidity.lt(90)].copy()
    out = np.full((365, 2, 24, 3), np.nan, dtype=np.float32)
    days = np.arange(1, 366)
    for (off, hour), group in dry.groupby(["day_off", "hour"]):
        dist = np.abs(days[:, None] - group.day.to_numpy())
        target = group.rentals.to_numpy(float)
        for i, width in enumerate((10, 22, 45)):
            weights = np.exp(-0.5 * (dist / width) ** 2)
            weights[(dist == 0) | (dist > 3 * width)] = 0
            den = weights.sum(axis=1)
            out[:, off, hour, i] = np.divide(
                (weights * target).sum(axis=1), den, out=np.full(365, np.nan), where=den > 0
            )
    return out


def weather_profile(data, base, profiles, full=True):
    """Добавляем масштаб обычного спроса и признаки соседних часов одной даты."""
    X = base.copy()
    d, h, off = (data[c].to_numpy(int) for c in ("day", "hour", "day_off"))
    dry = profiles[d - 1, off, h]
    for i, width in enumerate((10, 22, 45)):
        X[f"dry_{width}"] = dry[:, i]
    X["work_peak"] = (1 - off) * np.isin(h, [7, 8, 9, 17, 18, 19])
    X["peak_hour"] = (1 - off) * np.isin(h, [8, 18])
    X["weekend"] = (data.weekday >= 5).astype(int)
    X["monday"] = (data.weekday == 0).astype(int)
    X["sat"] = (data.weekday == 5).astype(int)
    X["sun"] = (data.weekday == 6).astype(int)
    if not full:
        return X
    X["temp_dev"] = X.temp - X.day_temp_mean
    X["temp_range"] = X.day_temp_max - X.day_temp_min
    weather = data.set_index(KEYS)

    def at(k, field):
        return weather[field].reindex(pd.MultiIndex.from_arrays([d, h + k])).to_numpy()

    for k in (-1, 1):
        for field in ("humidity", "visibility"):
            X[f"{field}_{k}"] = at(k, field)
        X[f"temp_delta_{k}"] = at(k, "temp") - X.temp
        X[f"humidity_delta_{k}"] = at(k, "humidity") - X.humidity
        for field in ("rain", "solar", "humidity"):
            arr = np.array([at(j * k, field) for j in range(1, 5)])
            cnt = np.isfinite(arr).sum(axis=0)
            X[f"window_{field}_{k}"] = np.nansum(arr, axis=0) / np.where(cnt, cnt, np.nan)
    X["rain_3h"] = X[["rain_offset_-1", "rain", "rain_offset_1"]].sum(axis=1, min_count=1)
    X["rain_5h"] = X[["rain_offset_-2", "rain_3h", "rain_offset_2"]].sum(axis=1, min_count=1)
    for col in ("wind", "visibility"):
        X[f"mean_{col}"] = data.groupby("day")[col].transform("mean")
    return X


@dataclass(frozen=True)
class Spec:
    engine: str
    loss: str
    relative: bool
    root: bool = False
    context: str = "full"


HOURLY = "hour_l1"
ENSEMBLE = "ensemble"
CONFIGS = {
    "lgb_count": Spec("lgb", "regression", False, context="base"),
    "lgb_ratio": Spec("lgb", "mae", True),
    "cat_ratio": Spec("cat", "MAE", True),
    "cat_sqrt": Spec("cat", "RMSE", False, root=True),
    "net_mean": Spec("nn", "smooth_l1", True, context="net_mean"),
    "net_median": Spec("nn", "smooth_l1", True, context="net_median"),
    "weather_net": Spec("weather", "smooth_l1", False, context="weather"),
    "kernel": Spec("kernel", "ridge", False, context="kernel"),
    "peak": Spec("peak", "smooth_l1", False, context="peak"),
    HOURLY: Spec("lgb", "mae", True, context="hour"),
}
FULL_NAMES = [k for k in CONFIGS if k != HOURLY]


def profiles_for(train):
    dry = dry_profiles(train)
    median = neural.median_profiles(train)
    return {
        "background": weather_net.context(train),
        "calendar": calendar_estimates(train),
        "dry": dry,
        "median": median,
        "edge": neural.edges(train, dry),
        "edge_median": neural.edges(train, median),
    }


def design(frame, profiles, context):
    if context == "peak":
        return commute.features(design(frame, profiles, "weather"), frame, profiles)
    if context == "weather":
        return weather_net.curve_features(frame, profiles["edge"], profiles["background"])
    if context == "kernel":
        return kernel_model.vectors(frame)
    full = context != "hour"
    X = feature_table(frame, profiles["calendar"], full)
    if context in ("net_mean", "net_median"):
        robust = context == "net_median"
        X = weather_profile(frame, X, profiles["median" if robust else "dry"])
        return neural.neural_features(
            X, frame, profiles["edge_median" if robust else "edge"], robust
        )
    if context != "base":
        X = weather_profile(frame, X, profiles["dry"], full)
    return X


def scale_for(X, spec):
    if not spec.relative:
        return np.ones(len(X))
    # При нехватке сухих часов берём более широкое окно. Нижняя граница
    # ограничивает дробь ночью, когда знаменатель мал.
    return X.dry_22.fillna(X.dry_45).fillna(500).clip(lower=35).to_numpy(dtype=float)


def fit_one(spec, X, train):
    if spec.engine == "peak":
        return commute.fit(X, train)
    if spec.engine == "weather":
        return weather_net.fit(X, train)
    if spec.engine == "kernel":
        return kernel_model.fit(X, train)
    if spec.engine == "nn":
        return neural.fit_networks(X, train, SEED + (100 if spec.context == "net_median" else 0))
    mask = train.open.eq(1).to_numpy()
    y = train.rentals.to_numpy() / scale_for(X, spec)
    if spec.root:
        y = np.sqrt(y)
    if spec.engine == "cat":
        model = CatBoostRegressor(
            iterations=1200,
            depth=6,
            learning_rate=0.05,
            border_count=96,
            l2_leaf_reg=2,
            loss_function=spec.loss,
            thread_count=2,
            random_seed=SEED,
            verbose=False,
            allow_writing_files=False,
        )
        return model.fit(X.loc[mask].fillna(-999), y[mask])
    model = lgb.LGBMRegressor(
        n_estimators=800,
        num_leaves=16,
        min_child_samples=18,
        learning_rate=0.045,
        reg_lambda=2,
        colsample_bytree=0.9,
        max_bin=127,
        objective=spec.loss,
        n_jobs=2,
        random_state=LGB_SEED,
        verbosity=-1,
        force_col_wise=True,
        deterministic=True,
    )
    return model.fit(X.loc[mask], y[mask]).booster_


def forecast_one(spec, model, X, frame):
    if spec.engine == "peak":
        return commute.forecast(model, X, frame)
    if spec.engine == "weather":
        return weather_net.forecast(model, X, frame)
    if spec.engine == "kernel":
        return kernel_model.forecast(model, X, frame)
    if spec.engine == "nn":
        return neural.forecast(model, X, frame)
    out = np.zeros(len(frame))
    mask = frame.open.eq(1).to_numpy()
    if mask.any():
        table = X.loc[mask]
        if spec.engine == "cat":
            pred = model.predict(table.fillna(-999), thread_count=2)
        else:
            pred = model.predict(table, num_threads=2, validate_features=True)
        pred = np.maximum(0, pred)
        out[mask] = (pred**2 if spec.root else pred) * scale_for(X, spec)[mask]
    if not np.isfinite(out).all():
        raise ValueError("Модель вернула некорректное число")
    return out


def fit_extra(train, profiles):
    x = drift.features(train, profiles, design(train, profiles, "weather"))
    snapshots = drift.fit(x, train, NETWORK_SEED, 1)
    return {f"param{j}_{k}": w for j, snap in enumerate(snapshots) for k, w in enumerate(snap)}


def network_prediction(state, frame, profiles):
    x = drift.features(frame, profiles, design(frame, profiles, "weather"))
    snapshots = [[state[f"param{j}_{k}"] for k in range(32)] for j in range(3)]
    return drift.forecast(x, snapshots, 1, frame)


def combine_saved(v4, nn, fraction):
    return (1.0 - fraction) * v4 + fraction * nn


def add_variants(oof):
    for name, pct in MIXES.items():
        if pct:
            oof[name] = combine_saved(oof["v4"], oof["drift"], pct)


def cross_validate(train, n=5):
    """Каждый день проверяется один раз. Валидационные цели не видны моделям."""
    y = train.rentals.to_numpy()
    folds = fold_assignment(train, n)
    oof = {key: np.full(len(train), np.nan) for key in ["median", *CONFIGS, "v1", "v2", ENSEMBLE]}
    for name in [*MIXES, "drift"]:
        oof[name] = np.full(len(train), np.nan)
    report = []
    for fold in range(n):
        select = folds == fold
        fit = train.loc[~select].reset_index(drop=True)
        valid = train.loc[select].drop(columns="rentals").reset_index(drop=True)
        if not set(fit.day).isdisjoint(valid.day):
            raise ValueError("Пересечение дат обучения и проверки")
        profiles = profiles_for(fit)
        oof["median"][select] = calendar_baseline(fit, valid)
        for context in dict.fromkeys(cfg.context for cfg in CONFIGS.values()):
            X = design(fit, profiles, context)
            V = design(valid, profiles, context)
            for name, spec in CONFIGS.items():
                if spec.context == context:
                    model = fit_one(spec, X, fit)
                    oof[name][select] = forecast_one(spec, model, V, valid)
        candidates = {k: oof[k][select] for k in FULL_NAMES}
        oof["v1"][select] = previous_blend(candidates)
        oof["v2"][select] = second_blend(candidates)
        oof[ENSEMBLE][select] = blend(candidates)
        state = refinement.train(fit, profiles, design(fit, profiles, "weather"))
        oof["v4"][select] = refinement.predict(
            state,
            valid,
            profiles,
            design(valid, profiles, "weather"),
            group_means(candidates)[0],
            candidates,
        )
        oof["drift"][select] = network_prediction(fit_extra(fit, profiles), valid, profiles)
        add_variants(oof)
        row = {name: mae(y[select], p[select]) for name, p in oof.items()}
        report.append({"fold": fold + 1, "hours": int(select.sum()), **row})
        print(
            f"Часть {fold + 1}/{n} · {select.sum()} часов · MAE v4 {row['v4']:.3f}",
            flush=True,
        )
    if not all(np.isfinite(p).all() for p in oof.values()):
        raise ValueError("Не все строки проверены")
    scores = {name: mae(y, p) for name, p in oof.items()}
    winner = FINAL
    return scores, report, winner, oof


def group_means(predictions):
    trees = np.mean(
        [predictions[k] for k in ("lgb_count", "lgb_ratio", "cat_ratio", "cat_sqrt")], axis=0
    )
    relative = (predictions["net_mean"] + predictions["net_median"]) / 2
    return trees, relative


def previous_blend(predictions):
    """Точный набор моделей первой отправки для парного сравнения по дням."""
    trees, relative = group_means(predictions)
    return (trees + relative) / 2


def second_blend(predictions):
    """Фиксированные веса семейств по локальной проверке. Все значения в арендах за час."""
    trees, relative = group_means(predictions)
    return (
        0.20 * trees
        + 0.10 * relative
        + 0.50 * predictions["weather_net"]
        + 0.20 * predictions["kernel"]
    )


def blend(predictions):
    """Половина веса у версии 2, половина у моделей с профилями по времени суток."""
    return 0.5 * second_blend(predictions) + 0.5 * predictions["peak"]


def members(winner):
    if winner in MIXES:
        return FULL_NAMES
    if winner not in [*FULL_NAMES, ENSEMBLE]:
        raise ValueError("Неизвестная модель")
    return FULL_NAMES if winner == ENSEMBLE else [winner]


def train_bundle(train, winner):
    profiles = profiles_for(train)
    models = {}
    for key in [*members(winner), HOURLY]:
        spec = CONFIGS[key]
        models[key] = fit_one(spec, design(train, profiles, spec.context), train)
    bundle = {"winner": winner, "profiles": profiles, "models": models}
    if winner in MIXES:
        bundle["refinement"] = refinement.train(train, profiles, design(train, profiles, "weather"))
        bundle["drift"] = fit_extra(train, profiles)
    return bundle


def predict_observations(bundle, observations, full=True):
    if full and (
        observations.empty
        or observations.duplicated(KEYS).any()
        or not observations.groupby("day").hour.nunique().eq(24).all()
    ):
        raise ValueError("Для суточного прогноза нужны все 24 часа")
    names = members(bundle["winner"]) if full else [HOURLY]
    predictions, tables = [], {}
    for name in names:
        spec = CONFIGS[name]
        if spec.context not in tables:
            tables[spec.context] = design(observations, bundle["profiles"], spec.context)
        predictions.append(
            forecast_one(spec, bundle["models"][name], tables[spec.context], observations)
        )
    if full and bundle["winner"] in MIXES:
        individual = dict(zip(names, predictions))
        base = refinement.predict(
            bundle["refinement"],
            observations,
            bundle["profiles"],
            tables["weather"],
            group_means(individual)[0],
            individual,
        )
        pct = MIXES[bundle["winner"]]
        if pct == 0:
            return base
        return combine_saved(
            base, network_prediction(bundle["drift"], observations, bundle["profiles"]), pct
        )
    return blend(dict(zip(names, predictions))) if len(names) > 1 else predictions[0]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save_bundle(bundle, directory):
    """Сохраняем деревья в форматах библиотек и числовые таблицы без pickle."""
    directory.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(directory / "profiles.npz", **bundle["profiles"])
    files = ["profiles.npz"]
    for key, model in bundle["models"].items():
        if CONFIGS[key].engine in ("nn", "weather", "kernel", "peak"):
            filename = key + ".npz"
            np.savez_compressed(directory / filename, **model)
        elif CONFIGS[key].engine == "cat":
            filename = key + ".cbm"
            model.save_model(str(directory / filename))
        else:
            filename = key + ".txt.gz"
            content = model.model_to_string().encode("utf-8")
            (directory / filename).write_bytes(gzip.compress(content, mtime=0))
        files.append(filename)
    if bundle["winner"] in MIXES:
        np.savez_compressed(directory / "refinement.npz", **bundle["refinement"])
        files.append("refinement.npz")
        np.savez_compressed(directory / "drift.npz", **bundle["drift"])
        files.append("drift.npz")
    manifest = {
        "format": MODEL_VERSION,
        "winner": bundle["winner"],
        "sha256": {name: digest(directory / name) for name in files},
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def load_bundle(directory):
    directory = Path(directory)
    meta = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if meta["format"] != MODEL_VERSION:
        raise ValueError("Версия модели не поддерживается")

    def checked(filename):
        path = directory / filename
        if digest(path) != meta["sha256"][filename]:
            raise ValueError(f"Контрольная сумма файла {filename} не совпадает")
        return path

    with np.load(checked("profiles.npz"), allow_pickle=False) as arrays:
        profiles = dict(arrays)
    models = {}
    for key in [*members(meta["winner"]), HOURLY]:
        if CONFIGS[key].engine in ("nn", "weather", "kernel", "peak"):
            with np.load(checked(key + ".npz"), allow_pickle=False) as arrays:
                model = dict(arrays)
        elif CONFIGS[key].engine == "cat":
            model = CatBoostRegressor()
            model.load_model(str(checked(key + ".cbm")))
        else:
            text = gzip.decompress(checked(key + ".txt.gz").read_bytes()).decode("utf-8")
            model = lgb.Booster(model_str=text)
        models[key] = model
    bundle = {"winner": meta["winner"], "profiles": profiles, "models": models}
    if meta["winner"] in MIXES:
        with np.load(checked("drift.npz"), allow_pickle=False) as arrays:
            bundle["drift"] = dict(arrays)
        with np.load(checked("refinement.npz"), allow_pickle=False) as arrays:
            bundle["refinement"] = dict(arrays)
    return bundle


def make_submission(bundle, test, template):
    if (
        list(template.columns) != ["id", TARGET]
        or len(test) != ROWS
        or len(template) != ROWS
        or not test.id.is_unique
        or not template.id.is_unique
        or set(template.id) != set(test.id)
    ):
        raise ValueError("Нарушена структура шаблона или id")
    values = pd.Series(predict_observations(bundle, test), index=test.id)
    result = template[["id"]].assign(**{TARGET: template.id.map(values)})
    check_submission(result, test, template)
    return result


def check_submission(result, test, template):
    if list(result.columns) != ["id", TARGET] or len(result) != ROWS:
        raise ValueError("Неверные столбцы или количество строк")
    if (
        not result.id.is_unique
        or not result.id.equals(template.id)
        or not result.id.str.fullmatch(r"[0-9]+").fillna(False).all()
        or set(result.id) != set(test.id)
    ):
        raise ValueError("Неверные id или порядок строк")
    v = result[TARGET]
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("Есть пропуски, бесконечные или отрицательные прогнозы")
    if not v[result.id.isin(test.loc[test.open.eq(0), "id"])].eq(0).all():
        raise ValueError("Ненулевой прогноз для закрытого часа")


def csv_bytes(frame):
    return frame.to_csv(index=False, float_format="%.6f", lineterminator="\n").encode("utf-8")


def write_outputs(output, bundle, test, template, scores, folds):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    expected = csv_bytes(make_submission(bundle, test, template))
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        save_bundle(bundle, staging / "model")
        restored = load_bundle(staging / "model")
        actual = make_submission(restored, test, template)
        if csv_bytes(actual) != expected:
            raise ValueError("После загрузки модели изменился CSV")
        (staging / "submission.csv").write_bytes(expected)
        result = pd.read_csv(staging / "submission.csv", dtype={"id": str})
        check_submission(result, test, template)
        report = {
            "seeds": {
                "drift": NETWORK_SEED,
                "weather_net": list(weather_net.SEEDS),
                "peak": list(commute.SEEDS),
                "refinement": list(refinement.SEEDS),
                "catboost": SEED,
                "lightgbm": LGB_SEED,
                "net_mean": list(range(SEED, SEED + neural.REPEATS)),
                "net_median": list(range(SEED + 100, SEED + 100 + neural.REPEATS)),
            },
            "winner": bundle["winner"],
            "rows": len(result),
            "sha256": sha256(expected).hexdigest(),
            "validation_mae": scores,
            "fold_mae": folds,
        }
        (staging / "bike_metrics.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        (output / "model").mkdir(exist_ok=True)
        for file in (staging / "model").iterdir():
            file.replace(output / "model" / file.name)
        for name in ("bike_metrics.json", "submission.csv"):
            (staging / name).replace(output / name)
    return result, report


def get_validation(train, path, retrain=False):
    """Файл с отложенными прогнозами нужен для отчёта. Обучение итоговых моделей его не читает."""
    if retrain:
        return cross_validate(train)
    cache = pd.read_csv(path)
    if not cache[KEYS].equals(train[KEYS]) or not np.array_equal(
        cache["fold"], fold_assignment(train)
    ):
        raise ValueError("Разбиение изменилось. Нужна повторная проверка --revalidate")
    y = train.rentals.to_numpy()
    oof = {k: cache[k].to_numpy() for k in cache if k not in [*KEYS, "fold"]}
    add_variants(oof)
    scores = {name: mae(y, p) for name, p in oof.items()}
    rows = []
    for i in range(5):
        ix = cache["fold"].to_numpy() == i
        rows.append(
            {
                "fold": i + 1,
                "hours": int(ix.sum()),
                **{name: mae(y[ix], p[ix]) for name, p in oof.items()},
            }
        )
    return scores, rows, FINAL, oof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Data"))
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument(
        "--verify", action="store_true", help="Сверить сохранённую модель и CSV без обучения"
    )
    parser.add_argument(
        "--revalidate", action="store_true", help="Заново провести пять разбиений по дням"
    )
    args = parser.parse_args()
    _, _, train, test, template = read_inputs(args.data)
    if args.verify:
        bundle = load_bundle(args.output / "model")
        path = args.output / "submission.csv"
        report = json.loads((args.output / "bike_metrics.json").read_text(encoding="utf-8"))
        if (
            digest(path) != report["sha256"]
            or csv_bytes(make_submission(bundle, test, template)) != path.read_bytes()
        ):
            raise ValueError("CSV отличается от прогнозов модели или записанного хеша")
        print(f"OK · {len(test)} строк · SHA-256 {digest(path)}")
        return
    scores, folds, winner, _ = get_validation(
        train, Path(__file__).with_name("validation.csv"), args.revalidate
    )
    bundle = train_bundle(train, winner)
    _, report = write_outputs(args.output, bundle, test, template, scores, folds)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
