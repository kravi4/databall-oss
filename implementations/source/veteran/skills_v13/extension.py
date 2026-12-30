"""Exploratory diagnostics, excluded from the three locked tests."""

from .base import pd, read, csv, ARMS, cases, L
from veteran.validation.score import designs, holm
import numpy as np
from itertools import combinations


def measure(g, u, v, w):
    t = (
        pd.DataFrame(
            dict(
                a=(g.actual - g[u]) ** 2 * w,
                b=(g.actual - g[v]) ** 2 * w,
                n=w,
                season=g.season,
            )
        )
        .groupby("season")
        .sum()
    )
    a, b, n = t.a.values, t.b.values, t.n.values
    M, S = designs(len(t), 10000, 13401)
    d = np.sqrt(b / n) - np.sqrt(a / n)
    draw = np.sqrt((M @ b) / (M @ n)) - np.sqrt((M @ a) / (M @ n))
    return [
        len(g),
        np.sqrt(a.sum() / n.sum()),
        np.sqrt(b.sum() / n.sum()),
        *np.quantile(draw, [0.025, 0.975]),
        (abs(S @ d) >= abs(d.sum()) - 1e-10).mean(),
    ]


def extra():
    rows = []
    screens = []
    for arm in ARMS:
        q = read("tracking").query("arm==@arm").assign(season=lambda x: x.year + 1)
        for k, z in q.groupby("metric"):
            for m in ["adjusted", "profile"]:
                rows.append([arm, k, m, *measure(z, "base", m, z.n)])
        e = read("pairs").query("arm==@arm").set_index(["season", "i", "j"])
        t = cases("unseen__" + arm)
        hits = np.zeros(len(t))
        for i, j in combinations(L[:5], 2):
            hits += pd.MultiIndex.from_arrays([t.season, t[i], t[j]]).isin(e.index)
        for name, mask in [
            ("all_known", hits == 10),
            ("some_unseen", hits < 10),
            ("mostly_unseen", hits < 5),
        ]:
            z = t[mask]
            if z.season.nunique() > 1:
                rows.append(
                    [
                        arm,
                        name,
                        "interactions",
                        *measure(z, "v13_def_role", "v13_joint", z.weight),
                    ]
                )
        s = cases("surplus_m__" + arm)
        for y in range(2020, 2027):
            test = s[s.season == y]
            tr = s[(s.season < y) & (s.label_at < test.cutoff.min())]
            for m in ["opponent.resolved_raw", "v12_joint", "v13_joint"]:
                r = (tr.actual - tr[m]).values
                draws = test[m].values[:, None] + r
                tail = np.sort(draws)[:, : max(1, len(r) // 10)].mean(1)
                for penalty in [0, 0.25, 0.5]:
                    u = draws.mean(1) - penalty * np.maximum(-tail, 0)
                    select = (u > 0) & (
                        pd.Series(u).rank(method="first", ascending=False).values
                        <= np.ceil(len(test) * 0.15)
                    )
                    screens.append(
                        [
                            arm,
                            y,
                            m,
                            penalty,
                            len(test),
                            select.sum(),
                            test.actual.values[select].sum(),
                            (test.actual.values[select] < 0).sum(),
                        ]
                    )
    q = pd.DataFrame(rows, columns="arm metric variant n base score low high p".split())
    q["holm"] = holm(q.p)
    csv(q, "extra")
    csv(
        pd.DataFrame(
            screens,
            columns="arm season model penalty n selected total_m negative".split(),
        ),
        "screen",
    )
    x = read("scenarios")
    csv(
        x.groupby(["arm", "method"])
        .agg(
            n=("mae", "size"),
            mae=("mae", "mean"),
            gain=("mean", "mean"),
            risk=("downside", "mean"),
            missing=("missing", "mean"),
        )
        .reset_index(),
        "rotations",
    )
    x = read("followup")
    csv(
        x.groupby(["arm", "horizon"])
        .agg(
            n=("id", "size"),
            linked=("games", "count"),
            pra=("pra_mean", "count"),
            games=("games", "mean"),
            observed=("observed", "mean"),
        )
        .reset_index(),
        "attrition",
    )
    rows = []
    rng = np.random.default_rng(13401)
    for n in [8, 9]:
        _, S = designs(n, 10000, 13401)
        for rho in [0, 0.4]:
            for effect in [0, 0.5, 1]:
                a = rng.multivariate_normal(
                    np.full(n, effect),
                    rho ** abs(np.subtract.outer(np.arange(n), np.arange(n))),
                    size=5000,
                )
                p = (abs(a @ S.T) >= abs(a.sum(1))[:, None] - 1e-10).mean(1)
                rows.append([n, rho, effect, (p < 0.05).mean(), (p < 0.05 / 3).mean()])
    csv(
        pd.DataFrame(rows, columns="years rho shift nominal first_holm".split()),
        "power",
    )


if __name__ == "__main__":
    extra()
