"""Восстановление спроса около полуночи по известным часам соседнего дня."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

HOURS = (0, 1, 2, 3, 23)
COLUMNS = [
    "day",
    "hour",
    "open",
    "day_off",
    "holiday",
    "rain",
    "humidity",
    "temp",
    "wind",
    "visibility",
    "rentals",
]


def design(known, df, h):
    first = h < 5

    def fill(rows, hour):
        return known.loc[known.index.get_level_values(1) == hour].droplevel(1).reindex(rows)

    v = df[df.hour == h]
    d = v.day.to_numpy() + (-1 if first else 1)
    u = fill(d, 23 if first else 0)
    z = fill(d, 22 if first else 1)
    anchor = u.rentals.to_numpy()
    second = z.rentals.to_numpy()
    off = u.day_off.to_numpy()
    work = v.day_off.to_numpy()
    valid = (v.open.to_numpy() > 0) & (u.open.to_numpy() == 1) & (z.open.to_numpy() == 1)
    features = []

    def add(*xx):
        features.extend(x for x in xx)

    wt = v.weekday.to_numpy()
    angle = 2 * np.pi * v.day.to_numpy() / 365
    add(
        off,
        work,
        work * off,
        0.8 * np.sin(angle),
        0.8 * np.cos(angle),
        wt == 0,
        wt == 5,
        wt == 6,
        wt == 4,
        np.eye(7)[wt] * 0.55,
        v.holiday.to_numpy(),
        u.holiday.to_numpy(),
    )
    for part in [u, v]:
        rain = part.rain.to_numpy()
        rh = part.humidity.to_numpy()
        temp = part.temp.to_numpy()
        add(
            np.log1p(5 * rain),
            (rain > 0) * 1.5,
            (rh - 65) / 30,
            (temp - 10) / 20,
            np.maximum(0, (rh - 76) / 15),
            part.wind.to_numpy() / 3,
            part.visibility.to_numpy() / 16000,
        )

    def diff(a):
        return v[a].to_numpy() - u[a].to_numpy()

    add(
        diff("temp") / 4,
        diff("humidity") / 10,
        diff("visibility") / 10000,
        (np.log1p(10 * z.rain.to_numpy())) * 0.4,
        (np.log(anchor + 20) - np.log(second + 20)) * 1.6,
        np.log((anchor + 25) / 450) * 0.8,
    )
    return valid, anchor, np.column_stack(features), v.index.to_numpy()


def fit_rows(frame):
    # В опорную таблицу входят только четыре пограничных часа обучающих дней.
    selected = frame[frame.hour.isin([0, 1, 22, 23])][COLUMNS].to_numpy(dtype=float)
    params = {"boundary": selected}
    frame = frame.reset_index(drop=True)
    known = frame.set_index(["day", "hour"]).sort_index()
    with threadpool_limits(limits=1):
        for h in HOURS:
            m, a, x, i = design(known, frame, h)
            y = frame.rentals.to_numpy()[i][m]
            x, a = x[m], a[m]
            w = (np.sqrt(y + 10) + np.sqrt(a + 10)) / 40
            target = np.log((y + 20) / (a + 20))
            rw = w
            for _ in range(4):
                model = Ridge(3).fit(x, target, sample_weight=rw)
                rw = w * np.minimum(1, 0.17 / (1e-5 + np.abs(target - model.predict(x))))

            params[f"ridge{h}"] = np.r_[model.intercept_, model.coef_]
    return params


def adjust(params, frame, base):
    known = (
        pd.DataFrame(params["boundary"], columns=COLUMNS).set_index(["day", "hour"]).sort_index()
    )
    frame = frame.reset_index(drop=True)
    out = base.copy()
    for h in HOURS:
        m, a, x, i = design(known, frame, h)
        if not np.any(m):
            continue
        coefficients = params[f"ridge{h}"]
        log_ratio = np.einsum("ni,i->n", x[m], coefficients[1:]) + coefficients[0]
        estimate = np.maximum(0, np.exp(np.clip(log_ratio, -20, 20)) * (a[m] + 20) - 20)
        rate = 0.375 if h in (23, 0, 1) else 0.20
        out[i[m]] += rate * (estimate - base[i[m]])
    return out
