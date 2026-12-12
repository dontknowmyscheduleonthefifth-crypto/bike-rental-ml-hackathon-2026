"""Почасовой прогноз по календарю, локальной погоде и её изменениям."""

import numpy as np


def curve_features(data, boundary=None, ctxt=None):
    f = data.sort_values(["day", "hour"])
    idx = np.argsort(np.lexsort((data.hour.to_numpy(), data.day.to_numpy())))
    if len(f) % 24 or not np.array_equal(f.hour.to_numpy(), np.tile(np.arange(24), len(f) // 24)):
        raise ValueError("Для расчёта нужны полные сутки")
    h = f.hour.to_numpy()
    d = f.day.to_numpy()
    wd = f.weekday.to_numpy()
    off = f.day_off.to_numpy()
    hol = f.holiday.to_numpy()
    work = 1 - off

    def grid(col):
        return f[col].to_numpy(float).reshape(-1, 24)

    def shift(v, k):
        lo = np.clip(h + k, 0, 23)
        return v[np.arange(len(h)) // 24, lo]

    def mean(a):
        return np.mean(a, axis=1).repeat(24)

    def win(a, first, last):
        return np.mean([shift(a, k) for k in range(first, last + 1)], axis=0)

    t, rh, w, vis, dew, sun, rain, snow = map(
        grid, ["temp", "humidity", "wind", "visibility", "dew", "solar", "rain", "snow"]
    )
    rh = np.where(rh > 0, rh, 100 * np.exp(-0.065 * (t - dew)))
    T, H, W, V, D, S, R, N = [a.ravel() for a in (t, rh, w, vis, dew, sun, rain, snow)]

    def pack(*xs):
        return np.nan_to_num(np.stack(xs, axis=1).astype("float32")).clip(-4.5, 4.5)

    hour_angle = 2 * np.pi * h / 24
    annual = 2 * np.pi * (d - 1) / 365
    date = [
        np.sin(annual),
        np.cos(annual),
        (d - 180) / 125,
        0.6 * np.sin(annual * 2),
        0.6 * np.cos(annual * 2),
    ]
    cycle = [
        np.sin(hour_angle),
        np.cos(hour_angle),
        0.5 * np.sin(hour_angle * 2),
        0.5 * np.cos(hour_angle * 2),
    ]
    peak = (np.isin(h, [7, 8, 9, 17, 18, 19])) * work
    rush = (np.isin(h, [8, 18])) * work
    hour = [(h == j) * 1.3 for j in range(24)]
    special = [
        off,
        hol * 0.65,
        peak,
        rush,
        (h <= 4) * off,
        (h >= 19) * off,
        ((h == 8) | (h == 7)) * work,
        ((h == 18) | (h == 19)) * work,
        (h < 5) * (wd == 0),
        (h < 5) * (wd == 5),
        (h > 17) * (wd == 4),
        (h > 17) * (wd == 6),
    ]
    week = [(wd == j) * 0.6 for j in range(7)]
    time = pack(
        *date,
        *cycle,
        *hour,
        *special,
        *week,
        (h <= 4) * (wd == 6),
        (h >= 12) * (wd == 5),
        (h >= 14) * (wd == 6),
        ((h >= 10) & (h <= 16)) * work,
        np.sin(annual * 3) * 0.25,
        np.cos(annual * 3) * 0.25,
        (wd == 0) * (h > 16),
        np.isin(h, [7, 8, 18]) * work,
        (wd == 4) * (h >= 7) * (h <= 16),
    )
    temp = [
        (T - 15) / 13,
        np.maximum(T - 26, 0) / 6,
        np.maximum(6 - T, 0) / 9,
        (mean(t) - 15) / 14,
        (T - mean(t)) / 5,
        (H - 60) / 33,
        (W - 1.6) / 1.8,
        (V - 15000) / 10000,
        S / 1.8,
        (T - D - 8) / 9,
        (mean(w) - 1.6) / 1.4,
        (mean(rh) - 60) / 33,
        (mean(vis) - 15000) / 8500,
        mean(sun) - 0.6,
        np.log1p(N),
        N > 0,
        (np.ptp(t, axis=1).repeat(24) - 10) / 7,
    ]
    # Как менялась погода в течение суток
    temp.extend(
        [
            (T - win(t, -3, 3)) / 2,
            (win(t, 1, 3) - win(t, -3, -1)) / 6,
            (win(w, -2, 2) - 1.7) / 1.8,
            (win(vis, -2, 2) - 13000) / 11000,
            (win(rh, -2, 2) - 60) / 33,
            (win(sun, -2, 2) - 0.5) / 1.5,
            (D - 5) / 16,
        ]
    )
    if ctxt is not None:
        z = ctxt[d - 1]
        temp.extend(
            [
                (mean(t) - z[:, 0]) / 7,
                (mean(t) - z[:, 1]) / 7,
                (T - z[:, 2]) / 12,
                (mean(vis) - z[:, 3]) / 11000,
                (mean(rh) - z[:, 4]) / 30,
                (mean(sun) - z[:, 5]) / 0.75,
            ]
        )
    # Часовой интервал осадков не всегда совпадает с интервалом снижения спроса.
    wet = []
    for k in (-2, -1, 0, 1, 2):
        v = shift(rain, k)
        wet.extend([np.log1p(5 * v), v > 0])
    for k in (-1, 1):
        wet.extend(
            [
                (shift(t, k) - T) / 3,
                (shift(rh, k) - H) / 13,
                (shift(vis, k) - V) / 9000,
                (shift(sun, k) - S) / 1.2,
            ]
        )
    for a, b in [(-5, -1), (1, 5)]:
        wet.extend(
            [
                np.log1p(5 * win(rain, a, b)),
                win(rain, a, b) > 0,
                (win(rh, a, b) - 60) / 33,
                win(sun, a, b) / 1.8,
            ]
        )
    wet.extend([np.log1p(mean(rain) * 24) / 2, mean(rain > 0) * 2])
    wet.extend(
        [
            np.maximum(0, (H - 77) / 12),
            np.maximum(0, (mean(rh) - 75) / 12),
            (win(rain, -1, 1) > 0) * 1.5,
            np.log1p(5 * win(rain, -1, 1)),
            (R > 0) * 1.8,
            (win(rain, -3, -1) > 0) * (h >= 3),
            (win(rain, 1, 3) > 0) * (h <= 20),
        ]
    )
    if boundary is not None:
        for i, delta in enumerate([h, 23 - h]):
            val = boundary[d - 1, i]
            mult = np.exp(-delta / 3.0)
            temp.extend(
                [
                    (val[:, 0] - 1) * mult * 2,
                    (val[:, 5] - 1) * mult,
                    np.log1p(val[:, 1]) * mult,
                    (val[:, 2] - 60) * mult / 30,
                    (val[:, 3] - T) * mult / 6,
                    val[:, 4] * mult,
                    np.isfinite(val[:, 0]) * mult,
                ]
            )
    return time[idx], pack(*temp)[idx], pack(*wet)[idx]


def train_curve(X, frame, seed, style=0, epochs=80):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mask = frame.open.eq(1).to_numpy()
    tt, ww, rr = [torch.from_numpy(a[mask]) for a in X]
    target = torch.tensor(frame.rentals.to_numpy()[mask] / 800, dtype=torch.float32)
    count = tt.shape[1] + ww.shape[1]

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.dry = nn.Sequential(
                nn.Linear(count, 96),
                nn.SiLU(),
                nn.Dropout(0.04),
                nn.Linear(96, 64),
                nn.SiLU(),
                nn.Dropout(0.02),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            self.wet = nn.Sequential(
                nn.Linear(count + rr.shape[1], 48),
                nn.SiLU(),
                nn.Dropout(0.08),
                nn.Linear(48, 24),
                nn.SiLU(),
                nn.Linear(24, 1),
            )

        def forward(self, i):
            dry = self.dry(torch.cat([tt[i], ww[i]], 1))[:, 0]
            wet = self.wet(torch.cat([tt[i] * 0.35, ww[i], rr[i]], 1))[:, 0]
            if style == 0:
                return torch.nn.functional.softplus(dry) * torch.sigmoid(2 + wet)
            if style == 1:
                return (1 + dry) * torch.sigmoid(2 + wet)
            if style == 2:
                return torch.nn.functional.softplus(dry + wet)
            raise ValueError("Недопустимый вариант сети")

    model = Network()
    optim = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.04)
    criterion = nn.SmoothL1Loss(beta=0.025)
    for epoch in range(epochs):
        if epoch in [int(0.66 * epochs), int(0.88 * epochs)]:
            optim.param_groups[0]["lr"] *= 0.25
        for ids in torch.randperm(len(tt)).split(256):
            optim.zero_grad()
            loss = criterion(model(ids), target[ids] ** (0.5 if style % 2 else 1))
            loss.backward()
            optim.step()
    return [p.detach().numpy().copy() for p in model.parameters()]


def curve_predict(X, weights, style):
    t, w, r = X

    def layers(x, params):
        x = x.astype(np.float64)
        for i in range(0, len(params), 2):
            x = np.einsum("ni,oi->no", x, params[i]) + params[i + 1]
            if i + 2 < len(params):
                x = x / (1 + np.exp(-np.clip(x, -100, 100)))
        return x[:, 0]

    dry = layers(np.column_stack([t, w]), weights[:8])
    wet = layers(np.column_stack([t * 0.35, w, r]), weights[8:])
    damp = 1 / (1 + np.exp(-np.clip(wet + 2, -100, 100)))
    if style == 0:
        pred = np.logaddexp(dry, 0) * damp
    elif style == 1:
        pred = (1 + dry) * damp
    elif style == 2:
        pred = np.logaddexp(dry + wet, 0)
    else:
        raise ValueError("Недопустимый вариант сети")
    return np.maximum(pred, 0) ** (1 + style % 2) * 800


def context(part):
    t = part.groupby("day")[["temp", "visibility", "humidity", "solar"]].mean()
    dist = np.arange(1, 366)[:, None] - t.index.to_numpy()

    def avg(num, width, sign):
        w = np.exp(-0.5 * (dist / width) ** 2)
        w[dist == 0] = 0
        if sign:
            w[dist * sign < 0] = 0
        denom = w.sum(1)
        return np.divide(
            (w * t.iloc[:, num].to_numpy()).sum(1), denom, out=np.full(365, np.nan), where=denom > 0
        )

    return np.stack(
        [avg(0, 4, 1), avg(0, 4, -1), avg(0, 21, 0), avg(1, 5, 0), avg(2, 5, 0), avg(3, 10, 0)],
        axis=1,
    )


# Два способа учесть влияние дождя и одна модель с квадратным корнем цели.
SEEDS = (152, 153, 154)


def fit(X, frame):
    weights = {}
    for style, seed in enumerate(SEEDS):
        arrays = train_curve(X, frame, seed, style)
        for j, array in enumerate(arrays):
            weights[f"net{style}_{j}"] = array
    return weights


def forecast(weights, X, frame):
    predictions = []
    for style in range(len(SEEDS)):
        arrays = [weights[f"net{style}_{j}"] for j in range(14)]
        predictions.append(curve_predict(X, arrays, style))
    return np.where(frame.open.eq(1), np.mean(predictions, axis=0), 0.0)
