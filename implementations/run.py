"""Run selected study estimators on local CSV tables. Outputs go to stdout."""

import argparse
import sys

import numpy as np
import pandas as pd

from portable import player, teammates, motion


def numeric(g, fields):
    if not np.isfinite(g[fields].to_numpy(float)).all():
        raise ValueError("Missing or infinite input")


def collect(g):
    fields = "total shots throws losses src rec fta fga credited".split()
    numeric(g, fields + ["mass"])
    if (
        g.duplicated(["id", "game_id"]).any()
        or (g.mass <= 0).any()
        or g.groupby("id").size().min() < 2
    ):
        raise ValueError(
            "Supply unique games, positive matched mass and at least two games per pair"
        )
    return teammates.collective(g).reset_index()


def forecast(g):
    numeric(g, ["season", "actual", "base", "x"])
    for key in ["label_at", "cutoff"]:
        g[key] = pd.to_datetime(g[key], utc=True).dt.tz_localize(None)
    if (g.label_at < g.cutoff).any() or not g.released.isin([0, 1]).all():
        raise ValueError("Invalid label times or exclusion flags")
    plan = dict(min_train=3, regularization=0.1, seed=42)
    g["forecast"], g["updated"], g["latest_train_label"] = player.fit(
        g, ["x"], "base", plan
    )
    return g


def rescore(g):
    numeric(g, ["season", "actual", "w", "control", "candidate"])
    if not 2 <= g.season.nunique() <= 15 or (g.w <= 0).any():
        raise ValueError(
            "Require 2–15 seasons and positive weights for exact sign flips"
        )
    names = "rows seasons effective_n control_rmse candidate_rmse difference gain low high sign_p mde".split()
    return pd.DataFrame([player.metrics(g, "candidate", "control")], columns=names)


def zones(g):
    numeric(g, ["hit", "z", "prior"])
    if (
        not g.hit.isin([0, 1]).all()
        or not g.z.isin(range(7)).all()
        or not g.prior.between(0, 1, inclusive="neither").all()
    ):
        raise ValueError("Invalid zone, hit or prior")
    ids, a, u, *_ = teammates.fit(g, "prior", True)
    result = pd.DataFrame(u, columns=[f"zone{k}" for k in range(7)])
    return result.assign(j=ids, global_offset=a)


def track(g):
    keys = ["possession", "frame", "slot"]
    numeric(g, ["x", "y", "px", "py", "frame", "slot"])
    if (
        g.duplicated(keys).any()
        or not g.slot.isin(range(10)).all()
        or not g.frame.isin(range(40)).all()
    ):
        raise ValueError("Require one row per possession, frame and roster slot")
    rows = []
    for pid, v in g.sort_values(keys).groupby("possession"):
        if len(v) != 400:
            raise ValueError("Require 40 complete frames per possession")

        def xy(x, y):
            return v[[x, y]].to_numpy(float).reshape(1, 40, 10, 2)

        full, pair, d, _ = motion.score(
            xy("px", "py"), xy("x", "y"), np.array([[0, 1]])
        )
        rows.append((pid, pair.item(), full.item(), d.mean()))
    return pd.DataFrame(
        rows, columns=["possession", "pair", "all_ten", "mean_error_ft"]
    )


RUN = {
    "forecast": forecast,
    "history": rescore,
    "shots": zones,
    "collective": collect,
    "tracking": track,
}


def run(name, g):
    if g.empty or g.isna().any().any():
        raise ValueError("Empty or incomplete table")
    return RUN[name](g.copy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=RUN)
    parser.add_argument("csv", type=argparse.FileType("r", encoding="utf-8"))
    args = parser.parse_args()
    strings = dict.fromkeys(["game_id", "id", "opp", "possession", "j"], str)
    run(
        args.method,
        pd.read_csv(args.csv, dtype=strings),
    ).to_csv(sys.stdout, index=False)
