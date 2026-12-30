"""Diagnostic exports and lineage for the V10 papers."""

import numpy as np
import pandas as pd
from .base import B, ALL, read, prior, csv, TEAM


def load(k):
    return pd.read_csv(B / (k + ".csv"))


def run():
    p = read("profiles").query("arm=='strict' and season<=2026")
    lag = p.merge(
        p.assign(season=p.season + 1), on=["season", "player_id"], suffixes=("", "_lag")
    )
    halves = pd.concat([load("halves"), load("usage_halves")]).query(
        "arm=='strict' and season<=2025"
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
    r = read("windows")
    for k in ["inc", "paired", "update"]:
        r[k] = (r.actual - r[k]) ** 2
    csv(
        r.groupby(["arm", "kind", "window"])
        .agg(
            n=("rid", "size"),
            inc=("inc", lambda x: x.mean() ** 0.5),
            paired=("paired", lambda x: x.mean() ** 0.5),
            update=("update", lambda x: x.mean() ** 0.5),
        )
        .reset_index(),
        "horizons",
    )
    g = read("economic")
    csv(
        g.groupby(["panel", "flag", "pick_phase_logit"])
        .agg(
            n=("rid", "size"),
            expected=("mu", "mean"),
            observed=("actual", "mean"),
            hit=("label", "mean"),
        )
        .reset_index(),
        "movement",
    )
    r = read("distributions")
    cols = ["crps", "brier", "logloss", "pit", "tail"] + [
        k + str(j)
        for k in ["interval", "coverage", "width", "pinball"]
        for j in [50, 80, 90, 95]
    ]
    d = (
        prior("risk")
        .query("target=='surplus_m' and season>=2020")
        .rename(columns={"panel": "arm", "method": "model"})
    )
    r = pd.concat([r, d], ignore_index=True)
    assert r.groupby(["arm", "model"]).size().eq(834).all()
    csv(r.groupby(["arm", "model"])[cols].mean().reset_index(), "density")
    csv(r.groupby(["arm", "phase", "model"])[cols].mean().reset_index(), "conditional")
    r = read("rotations")
    r["err"] = r.balanced - r.actual
    h = (
        r.groupby(TEAM)
        .agg(
            unseen=("spare", "first"),
            total=("actual", "sum"),
            bias=("err", "mean"),
            size=("err", "size"),
        )
        .reset_index()
    )
    h["missing"] = 240 - h.total
    csv(
        h.groupby(["arm", "season"])
        .agg(
            n=("size", "size"),
            observed=("total", "mean"),
            reserve=("unseen", "mean"),
            gap=("missing", "mean"),
            bias=("bias", "mean"),
        )
        .reset_index(),
        "reserves",
    )
    rows = []
    for k in load("primary").query("scope=='incumbent'").itertuples():
        f = read("cases/" + k.target + "__" + k.panel)
        w = np.ones(len(f)) if k.weight == "case" else f[k.weight].values
        for name in [k.reference, "v9_joint", "v10_joint"]:
            e = f[name] - f.actual
            rows.append(
                [
                    k.target,
                    name,
                    len(f),
                    f.v10_used.sum(),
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
    z = read("ledger")
    assert z.remainder.eq(0).all()
    print(
        z.groupby("reconciliation").agg(
            n=("raw", "size"), raw=("gap", lambda x: abs(x).sum())
        )
    )
    print(load("primary").groupby("scope").delta.apply(lambda x: (x < 0).sum()))


if __name__ == "__main__":
    run()
