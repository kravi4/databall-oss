"""Secondary checks. Annual resampling retains dependence within years."""

import pandas as pd
import numpy as np
from .base import read, prior, save, csv, ROOT, ARMS
from veteran.validation.score import designs


def compare(z, base, cand, root=True):
    g = (
        pd.DataFrame({"season": z.season, "a": base, "b": cand})
        .groupby("season")
        .agg(n=("a", "size"), a=("a", "sum"), b=("b", "sum"))
    )
    w, _ = designs(len(g), 10000, 10401)
    r = 0.5 if root else 1
    d = (w @ g.b.values / (w @ g.n.values)) ** r - (
        w @ g.a.values / (w @ g.n.values)
    ) ** r
    return [
        len(z),
        np.mean(base) ** r,
        np.mean(cand) ** r,
        *np.quantile(d, [0.025, 0.975]),
    ]


def run():
    rows = []
    aux = []
    cond = []
    stress = []
    for arm in ARMS:
        f = (
            read("official_games")
            .query("arm==@arm")
            .sort_values(["season", "game_id", "team"])
        )
        for k in ["baseline", "expected", "reverse", "def10", "scale", "adapt"]:

            def e(key):
                return (f[key] - f.pts).values

            def margin(key):
                return np.diff(e(key).reshape(-1, 2)).ravel()

            rows.append(
                [
                    arm,
                    "margin",
                    k,
                    *compare(f.iloc[::2], margin("epv") ** 2, margin(k) ** 2),
                ]
            )
            rows.append([arm, "scoring", k, *compare(f, e("epv") ** 2, e(k) ** 2)])
        r = read("rotations").query("arm==@arm")
        for label, h in [
            ("all", r),
            ("incoming", r[r.new == 1]),
            ("returning", r[r.new == 0]),
        ]:
            for k in [
                "partial",
                "direct",
                "balanced",
                "closed",
                "stack",
                "equal",
                "entropy",
                "v10_joint",
            ]:
                rows.append(
                    [
                        arm,
                        label,
                        k,
                        *compare(h, (h.route - h.actual) ** 2, (h[k] - h.actual) ** 2),
                    ]
                )
        g = read("economic").query("panel==@arm").copy()
        for k in ["phase_logit", "stack", "student", "beta", "v8"]:
            rows.append(
                [
                    arm,
                    "sign",
                    k,
                    *compare(g, (g.label - g.platt) ** 2, (g.label - g[k]) ** 2, False),
                ]
            )
        for y in range(2020, 2027):
            test = g[g.season == y]
            t = g[(g.season < y) & (g.label_at < test.cutoff.min())]
            for _, v in test.iterrows():
                a = t[t.phase == v.phase]
                mu = a.actual.mean() if len(a) else 0
                tau = (
                    max(0, a.actual.var() - a.scale.pow(2).mean())
                    if len(a) > 1
                    else 0.0
                )
                w = tau / (tau + v.scale**2) if len(a) > 1 else 1
                aux.append(
                    [
                        arm,
                        y,
                        v.rid,
                        v.phase,
                        v.actual,
                        v.mu,
                        w * v.mu + (1 - w) * mu,
                        w,
                        v.scale,
                    ]
                )
        for name, t in g.groupby("phase"):
            for k in ["platt", "phase_logit", "stack"]:
                cond.append(
                    [
                        arm,
                        name,
                        k,
                        len(t),
                        t.label.mean(),
                        t[k].mean(),
                        ((t[k] - t.label) ** 2).mean(),
                        t.loc[t["pick_" + k], "actual"].mean(),
                    ]
                )
        z = (
            read("insertion")
            .query("panel==@arm")
            .merge(
                prior("insertion")[["panel", "rid", "forecast"]].rename(
                    columns={"forecast": "v9"}
                ),
                on=["panel", "rid"],
                validate="1:1",
            )
        )
        for k in ["v9", "forecast"]:
            rows.append(
                [
                    arm,
                    "insertion",
                    k,
                    *compare(z, (z["mean"] - z.actual) ** 2, (z[k] - z.actual) ** 2),
                ]
            )
        for phase, t in z.groupby("phase"):
            stress.append(
                [
                    arm,
                    phase,
                    len(t),
                    t.health.mean(),
                    (t.health_load - t.health).mean(),
                    (t.sd_effect**2 - t.health_load).mean(),
                    t.efficiency.mean(),
                    (t.efficiency_load - t.efficiency).mean(),
                    (t.sd_effect**2 - t.efficiency_load).mean(),
                ]
            )
    a = pd.DataFrame(aux, columns="arm season rid phase actual mu eb w sd".split())
    save(a, "shrinkage")
    for arm, t in a.groupby("arm"):
        rows.append(
            [
                arm,
                "dollars",
                "eb",
                *compare(t, (t.mu - t.actual) ** 2, (t.eb - t.actual) ** 2),
            ]
        )
    csv(
        pd.DataFrame(rows, columns="arm endpoint model n base score low high".split()),
        "secondary",
    )
    csv(
        pd.DataFrame(
            cond, columns="arm phase model n actual forecast brier selected".split()
        ),
        "conditional_sign",
    )
    csv(
        pd.DataFrame(
            stress, columns="arm phase n health load skill first second last".split()
        ),
        "attribution",
    )
    # Historical slates and the reported negotiation log are separate evidence classes.
    a = pd.read_csv(ROOT / "veteran/results/market_slates.csv")
    csv(
        a.groupby(["arm", "season"])
        .agg(
            slates=("a", "size"),
            imputed=("imputed", lambda s: (s > 0).sum()),
            chosen=("selected", "sum"),
        )
        .reset_index(),
        "alternatives",
    )


if __name__ == "__main__":
    run()
