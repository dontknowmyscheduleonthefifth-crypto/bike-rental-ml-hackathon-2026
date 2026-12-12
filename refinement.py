"""Версия 4. Веса зависят от времени суток, зимнего сезона и близости осадков."""

import factors
import night
import numpy as np

SEEDS = (310, 311, 312)


def train(train_frame, profile, base):
    result = night.fit_rows(train_frame)
    result["sky"] = factors.sky_table(train_frame)
    X = factors.Xtables(train_frame, profile, result["sky"], base)
    for i, seed in enumerate(SEEDS):
        models = factors.fit(X, train_frame, seed, i)
        for j, snap in enumerate(models):
            for k, w in enumerate(snap):
                result[f"w{i}_{j}_{k}"] = w
    return result


def forecast(state, frame, profile, base):
    X = factors.Xtables(frame, profile, state["sky"], base)
    preds = []
    for i in range(len(SEEDS)):
        models = [[state[f"w{i}_{j}_{k}"] for k in range(26)] for j in range(3)]
        preds.append(factors.forecast(X, models, i, frame))
    return np.mean(preds, axis=0)


def combine(frame, trees, kernel, weather, peak, extra):
    # Сортируем ради скользящего окна. Восстанавливаем порядок до смешивания.
    ordered = frame.reset_index(drop=True).sort_values(["day", "hour"])
    wet = (
        ordered.groupby("day")
        .rain.transform(lambda x: x.rolling(7, center=True, min_periods=1).sum())
        .gt(0)
        .sort_index()
        .to_numpy()
    )
    late = (frame.hour.le(4) | frame.hour.ge(22) | frame.season.eq(0)).to_numpy()
    return np.where(
        late,
        0.20 * trees + 0.15 * kernel + 0.25 * weather + 0.25 * peak + 0.15 * extra,
        np.where(
            wet,
            0.2 * trees + 0.15 * kernel + 0.40 * peak + 0.25 * extra,
            0.14 * trees + 0.16 * kernel + 0.05 * weather + 0.4 * peak + 0.25 * extra,
        ),
    )


def predict(state, frame, profile, base, trees, individual):
    extra = forecast(state, frame, profile, base)
    weighted = combine(
        frame, trees, individual["kernel"], individual["weather_net"], individual["peak"], extra
    )
    return night.adjust(state, frame, weighted)
