"""Дополнительная проверка на 55 днях с календарным составом теста."""

from pathlib import Path

import bike_pipeline as bp
import numpy as np
import pandas as pd
import refinement


def evaluate(data_dir, seed):
    _, _, train, test, _ = bp.read_inputs(data_dir)
    # Выбор по сезону и типу дня не использует ответы.
    rng = np.random.default_rng(seed)
    keys = ["season", "day_off"]
    wanted = test.drop_duplicates("day").groupby(keys).size()
    groups = train.drop_duplicates("day").groupby(keys)
    days = np.concatenate(
        [
            rng.choice(groups.get_group(key).day.to_numpy(), size=count, replace=False)
            for key, count in wanted.items()
        ]
    )
    assert len(set(days)) == 55
    valid = train.day.isin(days)
    fit = train.loc[~valid].reset_index(drop=True)
    truth = train.loc[valid, "rentals"].to_numpy()
    query = train.loc[valid].drop(columns="rentals").reset_index(drop=True)
    profiles = bp.profiles_for(fit)
    predictions = {}
    for key in bp.FULL_NAMES:
        spec = bp.CONFIGS[key]
        X = bp.design(fit, profiles, spec.context)
        Y = bp.design(query, profiles, spec.context)
        model = bp.fit_one(spec, X, fit)
        predictions[key] = bp.forecast_one(spec, model, Y, query)
        print(key, round(bp.mae(truth, predictions[key]), 4), flush=True)
    old = bp.blend(predictions)
    state = refinement.train(fit, profiles, bp.design(fit, profiles, "weather"))
    new = refinement.predict(
        state,
        query,
        profiles,
        bp.design(query, profiles, "weather"),
        bp.group_means(predictions)[0],
        predictions,
    )
    print("Отложено дней", len(days), "часов", len(query))
    print("Версия 3", round(bp.mae(truth, old), 4))
    print("Версия 4", round(bp.mae(truth, new), 4))
    extra = bp.network_prediction(bp.fit_extra(fit, profiles), query, profiles)
    for pct in range(10, 71, 10):
        trial = bp.combine_saved(new, extra, pct / 100)
        print(f"Доля новой сети {pct}%", round(bp.mae(truth, trial), 5))
    scores = pd.DataFrame(
        {"day": query.day, "previous": np.abs(truth - old), "current": np.abs(truth - new)}
    )
    scores = scores.groupby("day").mean()
    print("С меньшей ошибкой", int((scores.current < scores.previous).sum()), "из", len(scores))


if __name__ == "__main__":
    for seed in [8149, 2367]:
        print("Разбиение", seed)
        evaluate(Path("Data"), seed)
