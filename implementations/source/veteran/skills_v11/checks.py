"""Exploratory diagnostics. No promotion decisions use this layer."""

from .base import read, parent, csv, B, ALL, ARMS
from .bench import project
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from veteran.validation.score import designs
import pandas as pd
import numpy as np


def run():
    rows = []
    risk = []
    actions = []
    alloc = []
    timing = []
    reliability = []
    for arm in ARMS:
        f = read("spatial_cases").query("arm==@arm").sort_values("available_at")
        base = ["distance", "distance2", "distance3", "rim", "three"]
        for fold, days in enumerate(np.array_split(f.available_at.unique(), 5)):
            if not fold:
                continue
            t = f[f.available_at < days.min()]
            z = f[f.available_at.isin(days)]
            for k in ["location", "nearest", "sticky", "uniform", "shuffled"]:
                cols = base + ([k] if k != "location" else [])
                sc = StandardScaler()
                m = LogisticRegression(C=0.1, max_iter=500).fit(
                    sc.fit_transform(t[cols]), t.target
                )
                p = m.predict_proba(sc.transform(z[cols]))[:, 1]
                rows.append(
                    [
                        arm,
                        fold,
                        k,
                        len(t),
                        len(z),
                        ((z.target - p) ** 2).mean(),
                        (p - z.target).mean(),
                        z.nearest.mean(),
                    ]
                )
        z = read("insertion").query("panel==@arm")
        old = parent("insertion").query("panel==@arm")
        assert np.array_equal(z.rid, old.rid)
        for name, g in [("V10", old), ("V11", z)]:
            for phase, h in [("all", g)] + list(g.groupby("phase")):
                b = h.groupby("season").agg(
                    n=("rid", "size"), base=("sq0", "sum"), score=("sq1", "sum")
                )
                w, _ = designs(len(b), 10000, 11401)
                u = w @ b.values
                d = np.sqrt(u[:, 2] / u[:, 0]) - np.sqrt(u[:, 1] / u[:, 0])
                risk.append(
                    [
                        arm,
                        phase,
                        name,
                        len(h),
                        np.sqrt(h.sq0.mean()),
                        np.sqrt(h.sq1.mean()),
                        *np.quantile(d, [0.025, 0.975]),
                    ]
                )
        e = read("economic").query("panel==@arm").sort_values(["move_date", "rid"])
        for k in ["mu", "rank11", "stack", "platt"]:
            for y, h in e.groupby("season"):
                t = e[(e.season < y) & (e.label_at < h.cutoff.min())]
                if not len(t):
                    continue
                threshold = t[k].quantile(1 - t.flag.mean())
                f = h[h[k] > threshold]
                timing.append(
                    [arm, k, y, len(h), len(f), threshold, f.actual.sum(), f.cost.sum()]
                )
        for k in ["prob", "platt"]:
            for j, h in e.groupby(pd.qcut(e[k], 10, labels=False, duplicates="drop")):
                reliability.append([arm, k, j, len(h), h[k].mean(), h.label.mean()])
        for vintage, reader in [("V10", parent), ("V11", read)]:
            f = (
                reader("frontier")
                .rename(columns={"limit10": "cap"})
                .query("arm==@arm and cap==.2 and rho==.4")
            )
            for k, h in f.groupby("policy"):
                for outside in [-0.25, 0, 0.25, 0.5, 1.0]:
                    actions.append(
                        [
                            arm,
                            vintage,
                            k,
                            outside,
                            len(h),
                            h.selected.sum(),
                            h.realized.sum(),
                            h.realized.sum() - outside * h.selected.sum(),
                        ]
                    )
            # Fix action volume to the robust policy's yearly count of one-leg groups.
            single = f[f.selected == 1]
            for y, h in single.groupby("season"):
                m = h[h.policy == "mean"]
                r = h[h.policy == "robust"]
                n = min(len(m), len(r))
                for name, u in [("mean", m), ("robust", r)]:
                    a = u.nlargest(n, "objective")
                    alloc.append(
                        [arm, vintage, y, name, n, a.cost.sum(), a.realized.sum()]
                    )
    for k, r, c in [
        ("within", rows, "arm fold model train n brier bias gap"),
        ("linked", risk, "arm phase model n base score low high"),
        ("outside", actions, "arm version model outside groups n value adjusted"),
        ("equal", alloc, "arm version season model n cost value"),
        (
            "sequential",
            timing,
            "arm model season eligible selected threshold value cost",
        ),
        ("bins", reliability, "arm model bin n expected observed"),
    ]:
        csv(pd.DataFrame(r, columns=c.split()), k)
    # additional single-variable tests on the earlier eligible selector
    c = pd.read_csv(B / "comparisons.csv")
    sel = pd.read_csv(B / "selection.csv")
    rows = []
    for r in c.query(
        "model=='incumbent.v11_joint' and panel in ['strict','strict_subset']"
    ).itertuples():
        if r.target not in [
            "unseen",
            "relocation",
            "rotation",
            "net_rating",
            "removal",
            "expansion",
            "opponent",
            "surplus_m",
            "wins",
        ]:
            continue
        g = read(f"cases/{r.target}__{r.panel}")
        g["best"] = g[r.reference]
        for h in sel[(sel.target == r.target) & (sel.panel == r.panel)].itertuples():
            g.loc[g.season == h.season, "best"] = g.loc[
                g.season == h.season, h.forecast
            ]
        w = None if r.weight == "case" else r.weight

        def loss(p):
            return np.sqrt(
                np.average((g.actual - p) ** 2, weights=None if w is None else g[w])
            )

        for k in ALL:
            p = project(g, [k], "best", w, "rmse", r.target)[0]
            rand = np.random.default_rng(11412)
            j = g.groupby(
                ["season", pd.qcut(g.best, 4, labels=False, duplicates="drop")]
            )[k].transform(lambda a: rand.permutation(a))
            q = project(g.assign(temp=j), ["temp"], "best", w, "rmse", r.target)[0]
            rows.append([r.target, k, len(g), loss(g.best), loss(p), loss(q)])
    csv(
        pd.DataFrame(rows, columns="target metric n base score shuffled".split()),
        "specialist",
    )


if __name__ == "__main__":
    run()
