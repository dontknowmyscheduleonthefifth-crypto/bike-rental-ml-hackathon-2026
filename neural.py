"""Небольшие сети для относительного спроса. PyTorch нужен только при обучении."""

import numpy as np

KEYS = ["day", "hour"]
REPEATS = 4


def median_profiles(part):
    """Взвешенная медиана по сухим часам других дней, без текущей даты."""
    ordered = part.sort_values(KEYS).copy()
    rainy = ordered.rain.gt(0)
    near_rain = rainy.groupby(ordered.day).rolling(5, center=True, min_periods=1).max()
    dry = ordered.loc[ordered.open.eq(1) & (near_rain.to_numpy() == 0) & ordered.humidity.lt(93)]
    out = np.full((365, 2, 24, 3), np.nan, dtype=np.float32)
    days = np.arange(1, 366)
    for (off, hour), group in dry.groupby(["day_off", "hour"]):
        group = group.sort_values("rentals")
        dist = np.abs(days[:, None] - group.day.to_numpy())
        target = group.rentals.to_numpy(float)
        for i, width in enumerate((10, 22, 45)):
            weights = np.exp(-0.5 * (dist / width) ** 2)
            weights[(dist == 0) | (dist > 3 * width)] = 0
            cumulative = np.cumsum(weights, axis=1)
            total = cumulative[:, -1]
            pos = np.argmax(cumulative >= 0.5 * total[:, None], axis=1)
            out[:, off, hour, i] = np.where(total > 0, target[pos], np.nan)
    return out


def edges(train, dry):
    """Профиль на границе суток. Знаменатель тоже исключает прогнозируемый день."""
    ref = train[train.open.eq(1)]
    out = np.full((365, 2, 6), np.nan, np.float32)
    for i, shift in enumerate([-1, 1]):
        pair = ref[ref.hour.isin([22, 23] if shift == -1 else [0, 1])].copy()
        pair["query"] = pair.day - shift
        pair = pair[pair["query"].between(1, 365)]
        den = dry[pair["query"].to_numpy() - 1, pair.day_off.to_numpy(), pair.hour.to_numpy(), 1]
        pair["index"] = pair.rentals.to_numpy() / np.maximum(35.0, den)
        summary = pair.groupby("query")[["index", "rain", "humidity", "temp", "day_off"]].mean()
        out[summary.index.to_numpy() - 1, i, :5] = summary.to_numpy()
        nearest = pair[pair.hour.eq(23 if shift == -1 else 0)]
        out[nearest["query"].to_numpy() - 1, i, 5] = nearest["index"].to_numpy()
    return out


def neural_features(X, frame, edge, robust):
    h = frame.hour.to_numpy()
    d = frame.day.to_numpy()
    a = frame.day_off.to_numpy()
    wd = frame.weekday.to_numpy()
    cols = []

    def add(*items):
        for v in items:
            cols.append(np.asarray(v))

    add(
        X.hour_sin,
        X.hour_cos,
        X.day_sin,
        X.day_cos,
        (d - 182) / 150,
        X.holiday,
        a,
        X.peak_hour,
        X.work_peak,
    )
    for j in range(7):
        add((wd == j) * 0.75)
    for j in range(24):
        add((h == j) * 0.9)
    add(
        (h <= 4) * a,
        (h >= 18) * a,
        (h <= 4) * (wd == 0),
        (h >= 19) * (wd == 4),
        ((h >= 6) & (h <= 9)) * a,
        ((h >= 17) & (h <= 19)) * a,
    )
    add(
        (X.temp - 14) / 15,
        (X.temp - 25).clip(lower=0) / 8,
        (X.day_temp_mean - 14) / 15,
        X.temp_dev / 6,
        (X.temp_range - 10) / 6,
        (X.humidity - 60) / 30,
        (X.day_humidity_mean - 60) / 30,
        (X.temp_minus_dew - 8) / 8,
        (X.wind - 1.6) / 2,
        (X.mean_wind - 1.6) / 1.4,
        (X.visibility - 14000) / 8500,
        (X.mean_visibility - 14000) / 8500,
        X.solar / 2,
        X.day_solar_mean / 0.9,
        np.log1p(X.snow),
        X.snow_positive,
        np.log1p(X.day_rain_total) / 2,
    )
    if robust:
        add(
            X.solar / (X.day_solar_mean + 0.3) / 2,
            X.temp.clip(upper=0) / 8,
            (X.dew - 4) / 18,
            X.day_temp_min / 20,
            X.day_temp_max / 25,
        )
    for k in [-1, 1]:
        if robust:
            add((X[f"visibility_{k}"] - 14000) / 12000)
        add(
            X[f"temp_delta_{k}"] / 2,
            X[f"humidity_delta_{k}"] / 12,
            (X[f"window_humidity_{k}"] - 60) / 30,
            X[f"window_solar_{k}"] / 2,
            np.log1p(X[f"window_rain_{k}"] * 5),
            X[f"window_rain_{k}"].gt(0),
        )
    for k in [-2, -1, 0, 1, 2]:
        rain = X[f"rain_offset_{k}"] if k else X.rain
        add(np.log1p(5 * rain), rain.gt(0))
    scale = X.dry_22.fillna(X.dry_45).fillna(500).clip(lower=35)
    add(
        np.log(scale / 600),
        X.dry_10 / scale - 1,
        X.dry_45 / scale - 1,
        X.demand_smooth_14d / scale - 1,
    )
    for i, delta in enumerate([h, 23 - h]):
        v = edge[d - 1, i]
        w = np.exp(-delta / 4)
        add(
            (v[:, 0] - 1) * w * 2,
            (v[:, 5] - 1) * w,
            np.log1p(v[:, 1]) * w,
            (v[:, 2] - 60) * w / 30,
            (v[:, 3] - X.temp) * w / 6,
            v[:, 4] * w,
            np.isfinite(v[:, 0]) * w,
        )
    arr = np.nan_to_num(np.stack(cols, axis=1).astype("float32")).clip(-4, 4)
    return arr, scale.to_numpy()


def mlp(width):
    from torch import nn

    return nn.Sequential(
        nn.Linear(width, 96),
        nn.SiLU(),
        nn.Dropout(0.12),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Dropout(0.08),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )


def train_nn(X, y, seed, root=False):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    net = mlp(X.size(1))
    optim = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.04)
    target = torch.tensor(np.sqrt(y) if root else y, dtype=torch.float32)
    loss = nn.SmoothL1Loss(beta=0.05)
    for epoch in range(50):
        if epoch in [34, 44]:
            optim.param_groups[0]["lr"] *= 0.3
        for idx in torch.randperm(len(X)).split(256):
            err = loss(1 + net(X[idx])[:, 0], target[idx])
            optim.zero_grad()
            err.backward()
            optim.step()
    return [param.detach().numpy().copy() for param in net.parameters()]


def fit_networks(matrix, train, seed):
    import torch

    torch.set_num_threads(1)
    values, scale = matrix
    active = train.open.eq(1).to_numpy()
    X = torch.from_numpy(values[active])
    y = train.rentals.to_numpy()[active] / scale[active]
    weights = {}
    for i in range(REPEATS):
        for j, p in enumerate(train_nn(X, y, seed + i, root=i % 2)):
            weights[f"net{i}_{j}"] = p
    return weights


def forecast(weights, matrix, frame):
    # Детерминированное применение линейных слоёв и SiLU. Один и тот же
    # порядок сложения для единичного дня и для пакетного прогноза.
    values, scale = matrix
    predictions = []
    for i in range(REPEATS):
        x = values.astype(np.float64)
        for j in range(0, 8, 2):
            x = np.einsum("ni,oi->no", x, weights[f"net{i}_{j}"]) + weights[f"net{i}_{j + 1}"]
            if j < 6:
                x = x / (1 + np.exp(-np.clip(x, -100, 100)))
        predictions.append(np.maximum(0, 1 + x[:, 0]) ** (1 + i % 2) * scale)
    return np.where(frame.open.eq(1), np.mean(predictions, axis=0), 0.0)
