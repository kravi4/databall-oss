from .base import B, ROOT, pd, csv, read
from .focus import compare
import numpy as np


def run():
    g = read("sensitivity")
    rows = []
    scores = []
    for arm, h in g.groupby("arm"):
        for years, t in [("all", h), ("warm", h[h.season > 2018])]:
            for a, b in [
                ("schedule", "candidate"),
                ("basic", "adjusted"),
                ("netOnly", "tactic"),
                ("schedule", "basic"),
                ("schedule", "adjusted"),
            ]:
                rows.append([arm, years, a, b, *compare(t, "season", "pts", a, b, 0.5)])
        for y, t in h.groupby("season"):
            scores.append(
                [
                    arm,
                    y,
                    len(t),
                    *[
                        np.mean((t.pts - t[k]) ** 2) ** 0.5
                        for k in [
                            "candidate",
                            "schedule",
                            "netOnly",
                            "tactic",
                            "basic",
                            "adjusted",
                        ]
                    ],
                ]
            )
    csv(
        pd.DataFrame(
            rows,
            columns="arm period control model n years base score low high p mde".split(),
        ),
        "robust",
    )
    csv(
        pd.DataFrame(
            scores,
            columns="arm season n candidate schedule netOnly tactic basic adjusted".split(),
        ),
        "ablate",
    )
    t = read("insertion")
    rows = []
    for arm, h in t.groupby("panel"):
        for k in ["pred_rotation", "pred_once", "forecast"]:
            z = h.copy()
            z[k] = z[k].fillna(z["mean"])
            rows.append([arm, k, *compare(z, "season", "actual", "mean", k, 0.5)])
    csv(
        pd.DataFrame(
            rows, columns="arm model n years base score low high p mde".split()
        ),
        "bridge",
    )
    x = read("recommendations")
    rows = []
    for arm, h in x.groupby("panel"):
        for model in ["sel_rank11", "sel_rank12", "sel_stack", "sel_platt"]:
            z = h[h[model]].sort_values(["season", "actual"])
            u = h[h.flag].sort_values(["season", "actual"])
            assert np.array_equal(u.season, z.season)
            k = pd.DataFrame(
                dict(
                    season=z.season.values, control=u.actual.values, new=z.actual.values
                )
            )
            d = k.groupby("season").agg(
                n=("new", "size"), base=("control", "sum"), score=("new", "sum")
            )
            b = np.random.default_rng(12401).multinomial(
                len(d), np.ones(len(d)) / len(d), 10000
            )
            delta = (b @ (d.score - d.base).values) / (b @ d.n.values)
            rows.append(
                [
                    arm,
                    model,
                    len(k),
                    (h[model] & h.flag).sum(),
                    u.actual.mean(),
                    z.actual.mean(),
                    *np.quantile(delta, [0.025, 0.975]),
                ]
            )
    csv(
        pd.DataFrame(rows, columns="arm model n overlap base score low high".split()),
        "economic_screen",
    )
    r = pd.read_csv(ROOT / "papers/020-reconstruction/tables/scores.csv")
    r = r[r.group.eq("All") & r.model.isin(["v17", "v18", "v19", "v20", "v21", "v22"])]
    assert r.success.eq(5).all() and len(r) == 6
    csv(r, "video")
    m = read("monitor")
    a = m.groupby("arm")[
        [
            "crps",
            "pit",
            "cover50",
            "cover80",
            "cover90",
            "cover95",
            "width90",
            "coverC",
            "losschance",
            "lossiso",
        ]
    ].mean()
    csv(a.reset_index(), "overall")
    z = read("shots")
    z = z[(z.fold > 0) & (z.arm == "strict")]
    rows = []
    for name in [k for k in z if k.startswith("p")]:
        rows.append(
            [
                name[1:],
                len(z),
                np.mean((z.target - z[name]) ** 2),
                np.mean(z[name] - z.target),
            ]
        )
    csv(pd.DataFrame(rows, columns="model n brier bias".split()), "within")
    d = pd.read_csv(B / "dynamic.csv")
    r = []
    for (arm, k), g in d.groupby(["arm", "model"]):
        r.append(
            [
                arm,
                k,
                g.n.sum(),
                g.transitions.sum(),
                np.average(g.brier, weights=g.n),
                np.average(g.logloss, weights=g.n),
                *[np.average(g[c] ** 2, weights=g.n) ** 0.5 for c in ["rmse", "tree"]],
                np.average(g.hazard, weights=g.transitions),
            ]
        )
    csv(
        pd.DataFrame(
            r, columns="arm model n transitions brier logloss rmse tree hazard".split()
        ),
        "dynamics",
    )
    obs = read("simulated")
    rows = []
    for (arm, new), g in obs.groupby(["arm", "new"]):
        for k in ["raw11", "adapted", "sim", "balanced"]:
            rows.append([arm, new, k, *compare(g, "season", "actual", "model", k, 0.5)])
    csv(
        pd.DataFrame(
            rows, columns="arm new model n years base score low high p mde".split()
        ),
        "rotation",
    )
    for k in ["sensitivity"]:
        (B / (k + ".csv")).rename(B / (k + "_scores.csv"))


if __name__ == "__main__":
    run()
