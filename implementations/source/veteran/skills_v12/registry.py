"""Diagnostic exports and lineage for the V12 papers."""

import numpy as np
import pandas as pd
from .base import B, ALL, read, csv


def load(k):
    return pd.read_csv(B / (k + ".csv"))


def run():
    p = read("profiles").query("arm=='strict' and season<=2026")
    lag = p.merge(
        p.assign(season=p.season + 1), on=["season", "player_id"], suffixes=("", "_lag")
    )
    halves = (
        load("halves")
        .rename(columns={"split": "r"})
        .query("arm=='strict' and season<=2025")
    )
    t = load("metric_tests")
    rows = []
    for k in ALL:
        h = halves[halves.metric == k].r
        a = t[t.model == "add_" + k]
        z = p[ALL].corr()[k].drop(k).abs()
        rows.append(
            [
                k,
                p[k].count(),
                h.mean(),
                h.std(),
                lag[k].corr(lag[k + "_lag"]),
                z.idxmax(),
                z.max(),
                (a.delta < 0).sum(),
                a.holm.min(),
                "experimental",
            ]
        )
    csv(
        pd.DataFrame(
            rows, columns="metric n halves sd lag peer corr gains holm status".split()
        ),
        "registry",
    )
    rows = []
    for k in load("primary").query("scope=='incumbent'").itertuples():
        f = read("cases/" + k.target + "__" + k.panel)
        w = np.ones(len(f)) if k.weight == "case" else f[k.weight].values
        for name in [k.reference, "v11_joint", "v12_joint"]:
            e = f[name] - f.actual
            rows.append(
                [
                    k.target,
                    name,
                    len(f),
                    f.v12_used.sum(),
                    f.player_id.nunique() if "player_id" in f else None,
                    f.team_id.nunique()
                    if "team_id" in f
                    else f.team.nunique()
                    if "team" in f
                    else None,
                    np.average(e, weights=w),
                    np.average(abs(e), weights=w),
                    np.average(e**2, weights=w) ** 0.5,
                    1
                    - np.average(e**2, weights=w)
                    / np.average(
                        (f.actual - np.average(f.actual, weights=w)) ** 2, weights=w
                    ),
                ]
            )
    csv(
        pd.DataFrame(
            rows, columns="target model n used players teams bias mae rmse r2".split()
        ),
        "fitstats",
    )
    print(load("primary").groupby("scope").delta.apply(lambda x: (x < 0).sum()))


if __name__ == "__main__":
    run()
