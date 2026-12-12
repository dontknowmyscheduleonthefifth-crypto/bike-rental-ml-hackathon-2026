"""Временные профили спроса с разной чувствительностью к погоде."""

import numpy as np

SEEDS = (126, 127, 128)
EPOCHS = 85


def features(X, df, profiles):
    _a, b, c = X
    d, h, wd, off, hol = [
        df[k].to_numpy(int) for k in ("day", "hour", "weekday", "day_off", "holiday")
    ]
    work = 1 - off
    t = h / 24 * 2 * np.pi
    season = d / 365 * 2 * np.pi

    def cols(*args):
        return np.nan_to_num(np.column_stack(args)).clip(-4, 4).astype("float32")

    calendar = cols(
        np.sin(season),
        np.cos(season),
        (d - 180) / 120,
        0.5 * np.sin(season * 2),
        0.5 * np.cos(season * 2),
        0.4 * np.sin(season * 3),
        0.4 * np.cos(season * 3),
        0.45 * np.exp(-0.5 * ((d[:, None] - np.arange(1, 366, 14)) / 14) ** 2),
    )
    peak = np.isin(h, [6, 7, 8, 9, 17, 18, 19]) * work
    late = h < 5
    evening = h >= 18
    hour = cols(
        np.sin(t),
        np.cos(t),
        np.sin(2 * t),
        np.cos(2 * t),
        np.eye(24)[h] * 1.3,
        off,
        (wd == 5),
        (wd == 6),
        0.5 * hol,
        peak,
        peak * (h < 12),
        peak * (h > 12),
        late,
        late * (wd == 0),
        late * (wd == 5),
        late * (wd == 6),
        evening,
        evening * (wd == 4),
        evening * (wd == 6),
        np.eye(7)[wd] * 0.45,
        off[:, None] * np.eye(24)[h] * 0.8,
    )
    edge = profiles["edge"][d - 1]
    near = []
    for i, dist in enumerate([h, 23 - h]):
        v = edge[:, i]
        far = np.exp(-dist / 4)
        rel = np.tanh(np.nan_to_num(v[:, 5] - 1) * 2)
        near.extend(
            [
                rel * far,
                rel * (dist < 3),
                np.nan_to_num(v[:, 4] - off) * far,
                np.nan_to_num(v[:, 4]) * far,
                (v[:, 1] > 0) * far,
            ]
        )
    other = cols(*near)
    # Температура, влажность и солнечная радиация из weather_net.curve_features.
    easy = cols(b[:, [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 16, 19, 20, 21, 22, 24, 25, 26]])
    # Дополнительные компоненты для пиков будних дней и вечерних или ночных часов.
    gates = cols(
        work * np.isin(h, [5, 6, 7, 8, 9, 10, 16, 17, 18, 19, 20]),
        np.ones(len(h)),
        (h < 8) | (h >= 17),
    )
    return hour, calendar, b, c, easy, other, gates


def weights(df):
    # Метки определяют только веса обучающих примеров. При прогнозе не используются.
    g = df.pivot(index="day", columns="hour", values="rentals")
    high = g.loc[:, 11:16].mean(axis=1)
    ix = df.groupby("day").agg(
        rain=("rain", "sum"), off=("day_off", "first"), operating=("open", "sum")
    )
    atyp = ix.index[(ix.off == 0) & (ix.rain == 0) & (g[8] < high * 0.85) & (ix.operating == 24)]
    return np.where(df.day.isin(atyp), 0.08, 1).astype("float32")


def fit_single(X, df, seed, style, epochs=EPOCHS):
    import torch
    import torch.nn.functional as F
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mask = df.open.eq(1).to_numpy()
    a, b, c, r, e, o, _g = xx = [torch.from_numpy(v[mask]) for v in X]
    wt = torch.from_numpy(weights(df)[mask])
    y = torch.tensor(df.rentals.to_numpy()[mask] / 800, dtype=torch.float32)

    def mlp(n, a, b, c, dp=0.04):
        return nn.Sequential(
            nn.Linear(n, a), nn.SiLU(), nn.Dropout(dp), nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c)
        )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.hour = mlp(a.shape[1], 64, 32, 12, 0.02)
            self.trend = mlp(b.shape[1], 32, 20, 12, 0.01)
            self.dry = mlp(24 + c.shape[1] + o.shape[1], 64, 32, 3)
            self.rain = mlp(r.shape[1] + e.shape[1] + 12, 48, 20, 3, 0.08)
            self.sens = nn.Linear(12, 3)

        def forward(self, a, b, c, r, e, o, g):
            h = self.hour(a)
            t = self.trend(b)
            coef = self.sens(h)
            day = self.dry(torch.cat([h * 0.35, t, c, o], 1))
            rain = self.rain(torch.cat([h * 0.15, r, e], 1))
            if style == 2:
                return (F.softplus(coef + day) * torch.sigmoid(2.5 + rain)).sum(1)
            if style == 0:
                return (
                    g * F.softplus(coef) * F.softplus(day + 0.55) * torch.sigmoid(2.5 + rain)
                ).sum(1)
            return (g * F.softplus(coef + day) * torch.sigmoid(2.5 + rain)).sum(1)

    model = Model()
    optim = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.04)
    batch = 256
    result = []
    for epoch in range(epochs):
        if epoch in [int(0.6 * epochs), int(0.85 * epochs)]:
            optim.param_groups[0]["lr"] *= 0.25
        model.train()
        for ids in torch.randperm(len(a)).split(batch):
            optim.zero_grad()
            p = model(*(v[ids] for v in xx))
            exponent = 0.6 if style == 1 else 1.0
            loss = F.smooth_l1_loss(p**exponent, y[ids] ** exponent, beta=0.03, reduction="none")
            (wt[ids] * loss).mean().backward()
            optim.step()
        if epoch in [int(0.8 * epochs), int(0.9 * epochs), epochs - 1]:
            model.eval()
            with torch.no_grad():
                result.append([p.detach().numpy().copy() for p in model.parameters()])
    return result


def fit(X, frame):
    return {
        f"w{style}_{ep}_{i}": p
        for style, seed in enumerate(SEEDS)
        for ep, params in enumerate(fit_single(X, frame, seed, style))
        for i, p in enumerate(params)
    }


def forward(X, params, style):
    # Нужна только NumPy. Порядок суммирования не зависит от размера запроса к сервису.
    a, b, c, r, e, o, g = X

    def linear(x, w, bias):
        return np.einsum("ni,oi->no", x, w, dtype=np.float64) + bias

    def layers(x, part):
        for i in range(0, 6, 2):
            x = linear(x, part[i], part[i + 1])
            if i < 4:
                x = x / (1 + np.exp(-np.clip(x, -100, 100)))
        return x

    h = layers(a, params[:6])
    t = layers(b, params[6:12])
    day = layers(np.column_stack([h * 0.35, t, c, o]), params[12:18])
    rain = layers(np.column_stack([h * 0.15, r, e]), params[18:24])
    coef = linear(h, *params[24:])
    wet = 1 / (1 + np.exp(-np.clip(2.5 + rain, -100, 100)))
    if style == 0:
        dry = np.logaddexp(0, coef) * np.logaddexp(0, day + 0.55)
    else:
        dry = np.logaddexp(0, coef + day)
    gate = 1 if style == 2 else g
    return (gate * dry * wet).sum(1) * 800


def forecast(weights, X, frame):
    preds = []
    for style in range(len(SEEDS)):
        for ep in range(3):
            params = [weights[f"w{style}_{ep}_{i}"] for i in range(26)]
            preds.append(forward(X, params, style))
    return np.where(frame.open.eq(1), np.mean(preds, axis=0), 0.0)
