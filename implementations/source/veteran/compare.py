"""Rebuild impact features and compare on the existing walk-forward folds."""

import numpy as np
import pandas as pd
from .benchmark import KEY, FIT, ROOT, extract, paired, predict, metrics, differences
from .impact import IMPACT, ROLE, STYLE, CACHE, build, read
from .prepare import prepare


def roles(k):
    return [f"{c}_{k}" for c in ROLE]


EXTRA = {
    "rapm": IMPACT,
    "roles": roles(10),
    "combined": IMPACT + roles(10),
    "combined6": IMPACT + roles(6),
    "combined16": IMPACT + roles(16),
    "augmented": FIT + IMPACT + roles(10),
    "tracked": IMPACT + roles("tracked"),
}


def load_sample():
    data = paired(extract())
    impact = pd.read_parquet(CACHE.parent / "impact.parquet")
    impact["move_date"] = pd.to_datetime(impact.move_date)
    joined = data.merge(
        impact, on=KEY + ["season", "arm", "cutoff"], how="left", validate="one_to_one"
    )
    if (
        not (joined.latest < joined.cutoff).all()
        or joined.loc[joined.arm == "strict", "non_strict"].ne(0).any()
    ):
        raise ValueError("Impact history failed cutoff or quality checks")
    for name, cols in EXTRA.items():
        subset = joined[joined.arm == "full"] if name == "tracked" else joined
        # Original fit covariates may need fold-specific imputation.
        if not np.isfinite(subset[[c for c in cols if c not in FIT]]).all().all():
            raise ValueError(name)
    return joined


def trade_profiles(sample):
    moves = read("player_features")
    keys = ["move_date", "arm", "season", "cutoff"]
    moves["move_date"] = pd.to_datetime(moves.move_date)
    eligible = sample[keys + ["team_id"]].rename(columns={"team_id": "to_team_id"})
    arrivals = moves.merge(eligible, on=keys + ["to_team_id"], validate="many_to_one")
    profiles = pd.read_parquet(CACHE.parent / "profiles.parquet")
    profiles["move_date"] = pd.to_datetime(profiles.move_date)
    out = arrivals[
        keys
        + ["trade_id", "player_id", "player", "from_team_id", "to_team_id", "workload"]
    ].merge(profiles, on=keys + ["player_id"], how="left", validate="one_to_one")
    out["net_rapm"] = out.off + out.defense
    probs = out[[f"role_{i}" for i in range(10)]]
    if not np.allclose(probs.sum(axis=1), 1) or not np.isfinite(out.net_rapm).all():
        raise ValueError("Missing traded player profile")
    out["cluster"] = probs.to_numpy().argmax(axis=1)
    out["membership"] = probs.max(axis=1)
    centers = pd.read_parquet(CACHE.parent / "centers.parquet")
    centers = centers[(centers.k == 10) & ~centers.tracking].copy()
    centers["move_date"] = pd.to_datetime(centers.move_date)
    by_date = centers.groupby(keys)[STYLE]
    z = (centers[STYLE] - by_date.transform("mean")) / by_date.transform("std")
    centers["role_traits"] = z.apply(
        lambda row: " + ".join(row.nlargest(2).index), axis=1
    )
    return out.merge(
        centers[keys + ["cluster", "role_traits"]],
        on=keys + ["cluster"],
        validate="many_to_one",
    ).sort_values(keys + ["player_id"])


def evaluate():
    sample = load_sample()
    pred = predict(sample, EXTRA)
    results = metrics(pred, EXTRA)
    diff = differences(pred, True)
    path = ROOT / "results"
    cols = KEY + [
        "season",
        "arm",
        "latest",
        "cutoff",
        "possessions",
        "non_strict",
        "incoming_players",
        "rated",
        "profiled",
        "prior_tracking",
        *IMPACT,
        *roles(10),
    ]
    for name, frame in [
        ("impact_features", sample[cols]),
        ("trade_profiles", trade_profiles(sample)),
        ("impact_metrics", results),
        ("impact_predictions", pred),
        ("impact_differences", diff),
    ]:
        frame.to_csv(path / f"{name}.csv", index=False, float_format="%.8f")
    print(
        results.loc[results.season == "overall"].pivot(
            index="model", columns="panel", values="rmse"
        )
    )
    print(diff.tail(8).to_string(index=False))


if __name__ == "__main__":
    prepare()
    build()
    evaluate()
