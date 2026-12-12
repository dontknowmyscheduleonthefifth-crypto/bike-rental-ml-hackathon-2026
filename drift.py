import commute
import numpy as np


def features(data, profile, base):
    a, b, c, r, _e, o, g = commute.features(base, data, profile)
    d, h, _off, wd = [data[v].to_numpy(dtype=int) for v in ("day", "hour", "day_off", "weekday")]

    def cols(*args):
        return np.nan_to_num(np.column_stack(args)).clip(-4, 4).astype("float32")

    # Крайние температуры, различия утра и вечера и недельный ритм.
    t = data.temp.to_numpy()
    rh = data.humidity.to_numpy()
    hourly = cols(
        a,
        0.35 * np.eye(7)[wd] * np.where(h <= 4, 1, np.where(h >= 17, -1, 0))[:, None],
        (h <= 3) * (wd == 6),
        (wd == 6) * (h >= 14),
        (wd == 5) * (h >= 10),
        np.where(h >= 17, 1, 0) * (wd == 0),
        0.40 * np.eye(24)[h] * (wd == 5)[:, None],
    )
    time = cols(b, 0.2 * np.exp(-0.5 * ((d[:, None] - np.arange(1, 366, 6)) / 5) ** 2))
    t0 = cols(
        c[:, [0, 1, 2, 3, 4, 10, 11, 12, 13, 16, 24, 25, 26]],
        np.maximum(t - 30, 0) / 4,
        np.maximum(t - 22, 0) / 10,
        np.maximum(15 - t, 0) / 18,
    )
    local = cols(
        c[:, [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 27, 28, 29]],
        np.maximum(rh - 70, 0) / 20,
    )
    rain = cols(r, c[:, [0, 3, 5, 7, 8, 9, 11, 12, 13, 17, 20, 21, 22]])
    return hourly, time, t0, local, rain, cols(c[:, 30:], o), g


def fit(X, df, seed, style, epochs=92):
    import torch
    import torch.nn.functional as F
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mask = df.open.eq(1).to_numpy()
    a, b, t, c, r, e, _g = xx = [torch.from_numpy(v[mask]) for v in X]
    days = torch.tensor(df.day.to_numpy()[mask] - 1, dtype=torch.long)
    h = torch.tensor(df.hour.to_numpy()[mask], dtype=torch.float32)
    wt = torch.from_numpy(commute.weights(df)[mask])
    y = torch.tensor(df.rentals.to_numpy()[mask] / 800, dtype=torch.float32)
    day_weights = torch.stack(
        [torch.ones_like(h), torch.cos(h / 24 * 6.28), torch.sin(h / 24 * 6.28)], dim=1
    )

    def mlp(n, a, b, c, dp=0.04):
        return nn.Sequential(
            nn.Linear(n, a), nn.SiLU(), nn.Dropout(dp), nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c)
        )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.hour = mlp(a.shape[1], 64, 32, 12, 0.015)
            self.trend = mlp(b.shape[1], 32, 20, 10, 0.012)
            self.base = mlp(22 + t.shape[1], 64, 32, 3, 0.04)
            self.sens = nn.Linear(12, 3)
            self.mod = mlp(c.shape[1] + e.shape[1] + t.shape[1] + 12, 48, 20, 3, 0.075)
            self.rain = mlp(r.shape[1] + 12, 44, 20, 3, 0.1)

        def forward(self, a, b, t, c, r, e, g):
            h = self.hour(a)
            cal = self.trend(b)
            coef = self.sens(h)
            dry = self.base(torch.cat([h * 0.24, cal, t], 1))
            weather = self.mod(torch.cat([h * 0.15, t * 0.45, c, e], 1))
            rain = self.rain(torch.cat([h * 0.12, r], 1))
            if style == 0:
                main = F.softplus(coef) * F.softplus(dry + 0.5)
            else:
                main = F.softplus(coef + dry)
            gate = g if style != 2 else 1
            return (
                gate * main * torch.exp(0.33 * torch.tanh(weather)) * torch.sigmoid(2.5 + rain)
            ).sum(1)

    model = Model()
    random_effect = nn.Parameter(torch.zeros(365, 3))
    optim = torch.optim.AdamW(
        [{"params": model.parameters()}, {"params": [random_effect], "lr": 0.004}],
        lr=0.004,
        weight_decay=0.035,
    )
    result = []
    for epoch in range(epochs):
        if epoch in [int(0.6 * epochs), int(0.85 * epochs)]:
            for group in optim.param_groups:
                group["lr"] *= 0.28
        for ids in torch.randperm(len(a)).split(288):
            optim.zero_grad()
            p = model(*(v[ids] for v in xx))
            effect = random_effect[days[ids]]
            if style != 1:
                p = p * torch.exp((effect * day_weights[ids]).sum(1))
            exponent = 0.72 if style == 1 else 1.0
            loss = F.smooth_l1_loss(p**exponent, y[ids] ** exponent, beta=0.022, reduction="none")
            ((wt[ids] * loss).mean() + 2.1 * effect.square().sum(1).mean()).backward()
            optim.step()
        if epoch in [int(0.77 * epochs), int(0.90 * epochs), epochs - 1]:
            result.append([p.detach().numpy().copy() for p in model.parameters()])
    return result


def forecast(X, models, style, frame):
    a, b, t, c, r, e, g = X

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
        cal = mlp(b, params[6:12])
        dry = mlp(np.column_stack([h * 0.24, cal, t]), params[12:18])
        coef = lin(h, *params[18:20])
        weather = mlp(np.column_stack([h * 0.15, t * 0.45, c, e]), params[20:26])
        rain = mlp(np.column_stack([h * 0.12, r]), params[26:32])
        gate = g if style != 2 else 1
        main = np.logaddexp(0, coef + dry)
        if style == 0:
            main = np.logaddexp(0, coef) * np.logaddexp(0, dry + 0.5)
        return (gate * main * np.exp(0.33 * np.tanh(weather)) * sigmoid(2.5 + rain)).sum(1) * 800

    return np.mean([once(w) for w in models], axis=0) * frame.open.to_numpy()
