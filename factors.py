import commute
import numpy as np


def sky_table(fit):
    # Максимумы за близкие дни. Текущие сутки исключаем.
    x = fit.pivot(index="day", columns="hour", values="solar")
    distance = np.abs(np.arange(1, 366)[:, None] - x.index.to_numpy())
    high = np.max(
        x.to_numpy()[None, :, :] * ((distance > 0) & (distance <= 24))[:, :, None], axis=1
    )
    return high


def Xtables(data, profile, sky, base):
    # Сравнение солнечной радиации с местным максимумом для этого часа.
    a, b, c, r, _e, o, g = commute.features(base, data, profile)
    d, h, wd, off, _hol = [
        data[k].to_numpy(int) for k in ("day", "hour", "weekday", "day_off", "holiday")
    ]
    s = data.solar.to_numpy()
    idx = np.argsort(np.lexsort((h, d)))

    def offset(x, i):
        return x[np.lexsort((h, d))].reshape(-1, 24)[
            np.arange(len(h)) // 24, np.clip((np.arange(len(h)) % 24) + i, 0, 23)
        ][idx]

    def roll(x, f, k):
        return np.mean([offset(x, i) for i in range(f, k + 1)], axis=0)

    def cols(*args):
        return np.nan_to_num(np.column_stack(args)).clip(-4, 4).astype("float32")

    weather = sky[d - 1, h]
    cloud = (weather - s) / (0.25 + weather)
    visibility = data.visibility.to_numpy()
    humidity = data.humidity.to_numpy()
    t = data.temp.to_numpy()
    rain = data.rain.to_numpy()
    warm = profile["background"][d - 1, 2]
    past = profile["background"][d - 1, 0]
    future = profile["background"][d - 1, 1]
    normal = c[:, 3] * 14 + 15
    wt = cols(
        (normal - warm) / 6,
        (normal - past) / 5,
        (normal - future) / 5,
        (warm - past) / 5,
        (t - 16) / 12,
        (t - normal) / 5,
        np.maximum(t - 22, 0) / 10,
        np.maximum(t - 29, 0) / 5,
        np.maximum(2 - t, 0) / 9,
        np.maximum(humidity - 74, 0) / 20,
        np.maximum(55 - humidity, 0) / 25,
        cloud - 0.3,
        roll(cloud, -2, 2) - 0.3,
        (weather > 0) * 1.0,
        (weather - s) / 2,
        roll(cloud, 0, 3) - 0.3,
        roll(cloud, -3, 0) - 0.3,
        (roll(visibility, -2, 2) - 14000) / 11000,
        (np.log1p(visibility) - 9.5),
        (humidity - 60) / 40,
        (data.dew.to_numpy() - 5) / 17,
    )
    wet = cols(
        r,
        (offset(humidity, 1) - humidity) / 15,
        roll(cloud, -1, 1),
        roll(cloud, 1, 3),
        roll(cloud, -3, -1),
        np.log1p(5 * roll(rain, 0, 1)),
        (roll(rain, 0, 1) > 0) * 1.5,
        (offset(t, 1) - t) / 3,
        np.log1p(5 * roll(rain, -1, 3)),
        (offset(humidity, 2) - humidity) / 20,
        (offset(visibility, 1) - visibility) / 11000,
        (offset(visibility, 2) - visibility) / 11000,
    )
    work = 1 - off
    extra = cols(
        1.0 * work,
        work * (h == 8),
        work * (h == 18),
        (h >= 11) * (h <= 16),
        work * (h <= 4),
        (wd == 0) * (h < 5),
        (wd == 6) * (h >= 17),
        (wd == 4) * (h > 17),
        (wd == 5) * (h < 5),
        0.45 * np.eye(7)[wd] * np.where(h <= 4, 1, np.where(h >= 17, -1, 0))[:, None],
        0.7 * np.eye(24)[h] * np.where(wd == 5, 1, np.where(wd == 6, -1, 0))[:, None],
    )
    return cols(a, extra), b, cols(c[:, :30], wt * 0.65), wet, cols(c[:, 30:], o), g


def fit(X, df, seed, style, epochs=89):
    import torch
    import torch.nn.functional as F
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mask = df.open.eq(1).to_numpy()
    a, b, c, r, e, _g = xx = [torch.from_numpy(v[mask]) for v in X]
    wt = torch.from_numpy(commute.weights(df)[mask])
    y = torch.tensor(df.rentals.to_numpy()[mask] / 800, dtype=torch.float32)

    def mlp(n, a, b, c, dp=0.04):
        return nn.Sequential(
            nn.Linear(n, a), nn.SiLU(), nn.Dropout(dp), nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c)
        )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.hour = mlp(a.shape[1], 64, 32, 12, 0.015)
            self.trend = mlp(b.shape[1], 32, 20, 10, 0.015)
            self.dry = mlp(22 + c.shape[1] + e.shape[1], 64, 32, 4, 0.065)
            self.rain = mlp(r.shape[1] + c.shape[1] + 12, 48, 20, 4, 0.105)
            self.sens = nn.Linear(12, 4)

        def forward(self, a, b, c, r, e, g):
            h = self.hour(a)
            t = self.trend(b)
            coef = self.sens(h)
            day = self.dry(torch.cat([h * 0.21, t, c, e], 1))
            rain = self.rain(torch.cat([h * 0.14, r, c * 0.65], 1))
            gate = torch.cat([g, g[:, 1:2]], 1) if style == 1 else 1.0
            z = coef + day
            if style == 0:
                dry = F.softplus(coef) * F.softplus(day + 0.55)
            elif style == 1:
                dry = F.softplus(z)
            else:
                dry = F.softplus(z) * torch.sigmoid(2.0 + coef)
            return (gate * dry * torch.sigmoid(2.4 + rain)).sum(1)

    model = Model()
    optim = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.035)
    result = []
    for epoch in range(epochs):
        if epoch in [int(0.63 * epochs), int(0.85 * epochs)]:
            optim.param_groups[0]["lr"] *= 0.25
        model.train()
        for ids in torch.randperm(len(a)).split(288):
            optim.zero_grad()
            p = model(*(v[ids] for v in xx))
            exponent = 0.76 if style == 2 else 1.0
            loss = F.smooth_l1_loss(p**exponent, y[ids] ** exponent, beta=0.022, reduction="none")
            (wt[ids] * loss).mean().backward()
            optim.step()
        if epoch in [int(0.77 * epochs), int(0.90 * epochs), epochs - 1]:
            result.append([p.detach().numpy().copy() for p in model.parameters()])
    return result


def forecast(X, models, style, frame):
    a, b, c, r, e, g = X

    def lin(x, w, b):
        return np.einsum("ni,oi->no", x, w, dtype=np.float64) + b

    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -100, 100)))

    def mlp(x, params):
        for i in range(0, 6, 2):
            x = lin(x, params[i], params[i + 1])
            if i < 4:
                x = x * sigmoid(x)
        return x

    def once(params):
        h = mlp(a, params[:6])
        t = mlp(b, params[6:12])
        day = mlp(np.column_stack([h * 0.21, t, c, e]), params[12:18])
        rain = mlp(np.column_stack([h * 0.14, r, c * 0.65]), params[18:24])
        coef = lin(h, *params[24:])
        gate = np.column_stack([g, g[:, 1]]) if style == 1 else 1.0
        dry = np.logaddexp(0, coef + day)
        if style == 0:
            dry = np.logaddexp(0, coef) * np.logaddexp(0, day + 0.55)
        elif style == 2:
            dry = dry * sigmoid(2.0 + coef)
        return (gate * dry * sigmoid(2.4 + rain)).sum(1) * 800

    return np.mean([once(w) for w in models], axis=0) * frame.open.to_numpy()
