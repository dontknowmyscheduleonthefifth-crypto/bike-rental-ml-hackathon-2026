"""Ядровая регрессия для близких часов, дат и погодных условий."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits


def vectors(frame):
    f = frame.sort_values(["day", "hour"])
    idx = np.argsort(np.lexsort((frame.hour.to_numpy(), frame.day.to_numpy())))
    vals = []

    def add(*cols):
        vals.extend(np.asarray(c) for c in cols)

    def grid(name):
        return f[name].to_numpy(float).reshape(-1, 24)

    def mean(a):
        return np.nanmean(a, axis=1).repeat(24)

    def at(a, k):
        lo = np.clip(h + k, 0, 23)
        return a[np.arange(len(h)) // 24, lo]

    d, h, wd, off, holiday = (
        f[k].to_numpy(int) for k in ["day", "hour", "weekday", "day_off", "holiday"]
    )
    t, hum, w, vis, sun, rr, snow = map(
        grid, ["temp", "humidity", "wind", "visibility", "solar", "rain", "snow"]
    )
    hum = np.where(hum > 0, hum, 100 * np.exp(-0.065 * (t - grid("dew"))))
    T, H, W, V, S, _, N = [a.ravel() for a in (t, hum, w, vis, sun, rr, snow)]
    add(d, h, wd, off, holiday, d * 24 + h)
    add(T / 10, mean(t) / 16, np.maximum(T - 26, 0) / 7)
    add(
        H / 55,
        mean(hum) / 70,
        W / 5,
        mean(w) / 3,
        V / 24000,
        mean(vis) / 19000,
        S / 2.5,
        mean(sun) / 1.2,
        np.log1p(N) / 1.6,
    )
    for k in [0, -1, 1, -2, 2]:
        r = at(rr, k)
        add((r > 0) / (1 + abs(k) * 0.55), np.log1p(r * 4) / (2 + abs(k) * 1.5))
    add(np.log1p(mean(rr) * 24) / 3, (at(hum, 1) - at(hum, -1)) / 27, (at(t, 1) - at(t, -1)) / 6)
    return np.nan_to_num(np.stack(vals, axis=1).astype("float32"))[idx]


def kernel(a, b):
    d, h, wd, off, hol, time = [np.abs(np.subtract.outer(a[:, i], b[:, i])) for i in range(6)]

    def rbf(x, scale):
        return np.exp(-0.5 * (x / scale) ** 2)

    def sim(start, stop, scale=1.0):
        return np.exp(
            -0.5
            * cdist(a[:, start:stop], b[:, start:stop], "sqeuclidean").astype("float32")
            / (scale * scale)
        )

    tt = sim(6, 9)
    wt = sim(9, 18, 1.3)
    rain = sim(18, 28, 1.4)
    detail = sim(28, None, 1.5)
    equal = h == 0
    # Единичный час может отличаться от соседних даже при одинаковой погоде.
    near = rbf(h, 2.4)
    week = wd == 0
    same = off == 0
    Kh = 0.30 + 0.42 * near + 0.28 * equal
    Ko = 0.36 + 0.64 * same
    Kt = Kh * Ko
    annual = rbf(d, 52)
    fortnight = rbf(d, 15)
    # Основной почасовой ритм, затем поправки по погоде, затем локальный сдвиг.
    k = (
        Kt * (1.3 + 0.6 * annual + 0.08 * fortnight + 0.45 * tt + 0.12 * tt * annual)
        + 0.05 * week * Kh
        + 0.04 * (hol == 0) * Kh
    )
    k += 0.12 * wt * (0.6 + 0.4 * Kt) * (0.65 + 0.35 * tt)
    k += 0.45 * rain * (0.4 + 0.6 * Kt) * (0.6 + 0.4 * tt) * (0.7 + 0.3 * detail)
    k += 0.05 * rbf(time, 5) + 0.024 * rbf(time, 25)
    return k


def matrix(x, z):
    # Не создаём одновременно все промежуточные квадраты расстояний.
    m = np.empty((len(x), len(z)), np.float32)
    for i in range(0, len(x), 192):
        j = min(i + 192, len(x)) if x is z else len(z)
        m[i : i + 192, :j] = kernel(x[i : i + 192], z[:j])
        if x is z:
            m[:i, i : i + 192] = m[i : i + 192, :i].T
    return m


def train_gp(x, y):
    k = matrix(x, x)
    noise = 0.018
    tgt = np.sqrt(y.astype(np.float32) / 800) - 0.8
    alpha = None
    reg = None
    for loop in range(3):
        if loop:
            resid = reg * alpha
            weight = np.minimum(1, (0.11 / (np.abs(resid) + 1e-5)) ** 1.5)
        else:
            weight = np.ones(len(x), dtype=np.float32)
        reg = noise / np.maximum(weight, 0.025)
        mat = k.T.copy(order="F")
        mat.flat[:: len(x) + 1] += reg
        alpha = cho_solve(
            cho_factor(mat, lower=True, overwrite_a=True, check_finite=False),
            tgt,
            check_finite=False,
        )
        del mat
    return alpha


def fit(X, frame):
    mask = frame.open.eq(1).to_numpy()
    x = X[mask]
    with threadpool_limits(limits=1):
        alpha = train_gp(x, frame.rentals.to_numpy()[mask])
    return {"reference": x, "coef": alpha}


def forecast(model, X, frame):
    k = matrix(X, model["reference"])
    # Одинаковая сумма для одного дня и для пакетной отправки.
    z = np.einsum("ni,i->n", k, model["coef"], dtype=np.float64)
    return np.where(frame.open.eq(1), 800 * np.maximum(0.8 + z, 0) ** 2, 0.0)
