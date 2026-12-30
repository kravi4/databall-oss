import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from veteran.validation.score import Scores
from veteran.skills_v7.routing import capped
from .base import V7, TEAM, ARMS, ALL, B, OUT, PLAN, save


def project(m, allowed, curvature=1.0):
    assert allowed.sum() >= 5
    low, high = -1000.0, 1000.0
    for _ in range(48):
        mid = (low + high) / 2
        a = np.where(allowed, np.clip(m - mid / curvature, 0, 48), 0)
        if a.sum() > 240:
            low = mid
        else:
            high = mid
    assert abs(a.sum() - 240) < 1e-7
    return a


def lineups(m):
    # Systematic sampling on a circle, one representative of each constant cell.
    edges = np.cumsum(m)
    cuts = np.unique(np.r_[0, edges % 48, 48])
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 1e-8:
            continue
        idx = np.searchsorted(edges, (a + b) / 2 + 48 * np.arange(5))
        assert len(set(idx)) == 5 and max(idx) < len(m)
        yield idx, b - a


def hurdle(t, h, cols):
    scaler = StandardScaler()
    x = scaler.fit_transform(t[cols].fillna(0)).clip(-4, 4)
    z = scaler.transform(h[cols].fillna(0)).clip(-4, 4)
    y = t.actual.to_numpy()
    p = LogisticRegression(C=0.2, max_iter=400).fit(x, y > 0).predict_proba(z)[:, 1]
    mu = Ridge(alpha=0.1 * len(t)).fit(x[y > 0], y[y > 0]).predict(z).clip(0, 48)
    return p * mu, p


def run():
    loc = OUT / "minutes"
    loc.mkdir()
    scorer = Scores(loc, PLAN)
    rows = []
    units = []
    for arm in ARMS:
        g = pd.read_parquet(B / f"cases/rotation__{arm}.parquet")
        a = pd.read_parquet(V7 / f"audit_{arm}.parquet")
        g = g.merge(
            a[["case_id", "arrival", "base_only", "role_only", "hurdle", "projected"]],
            on="case_id",
            validate="1:1",
        )
        g["incoming"] = g.arrival.eq(True).astype(float)
        g["competition"] = g.groupby(TEAM).after.transform(lambda x: (x > 20).sum())
        g["shift"] = g.after - g.before
        g["exit"] = g.after.eq(0) * 1.0
        for k in [
            "shared",
            "specialist",
            "partial",
            "euclidean",
            "budget",
            "kl",
            "quadratic",
        ]:
            g[k] = g.anchor
        cols = [
            "before",
            "after",
            "shift",
            "exit",
            "competition",
            "incoming",
            "k_play",
            "k_time",
            "k_trend",
            "k_hurt",
            "k_usage",
        ] + ALL
        g["prob8"] = np.nan
        g["priorprob"] = np.nan
        for year in range(2019, 2027):
            h = g[g.season == year]
            t = g[(g.season < year) & (g.label_at < h.cutoff.min())]
            g.loc[h.index, "shared"], g.loc[h.index, "prob8"] = hurdle(t, h, cols)
            g.loc[h.index, "priorprob"] = (t.actual > 0).mean()
            for v in [0, 1]:
                train = t[t.incoming == v]
                test = h[h.incoming == v]
                s, p = hurdle(train, test, cols)
                g.loc[test.index, "specialist"] = s
                alpha = len(train) / (len(train) + 500)
                g.loc[test.index, "partial"] = (
                    alpha * s + (1 - alpha) * g.loc[test.index, "shared"]
                )
        for key, u in g.groupby(TEAM):
            m = u.partial.to_numpy(float)
            active = u.after.gt(0).to_numpy()
            budget = project(m, active)
            g.loc[u.index, "budget"] = budget
            g.loc[u.index, "euclidean"] = project(u.shared.to_numpy(), active)
            g.loc[u.index, "kl"] = capped(np.where(active, m.clip(0.001), 0), 240)
            g.loc[u.index, "quadratic"] = project(
                m + 0.3 * u.quality.fillna(0).to_numpy(),
                active,
                1 + u.k_hurt.fillna(0).to_numpy(),
            )
            check = np.zeros(len(m))
            for ids, duration in lineups(budget):
                check[ids] += duration
                units.append([*key, duration, *u.player_id.to_numpy()[ids]])
            np.testing.assert_allclose(check, budget, atol=1e-6)
        # Exact cold-start tie. The archived rounded slot totals differ by under 1e-5 minutes.
        cold = g.season.eq(2018)
        for k in ["budget", "euclidean", "kl", "quadratic"]:
            g.loc[cold, k] = g.loc[cold, "anchor"]
        hit = g.incoming.eq(1)
        for name, mask in [
            ("all", g.anchor.notna()),
            ("arrivals", hit),
            ("returning", ~hit & g.before.gt(0) & g.after.gt(0)),
            ("departing", ~hit & g.after.eq(0)),
        ]:
            scorer.panel(
                g[mask],
                name,
                arm,
                "anchor",
                [
                    "shared",
                    "specialist",
                    "partial",
                    "budget",
                    "euclidean",
                    "kl",
                    "quadratic",
                    "base_only",
                    "role_only",
                    "hurdle",
                    "projected",
                    "v8_joint",
                    "v7_joint",
                ],
                ["case_id"],
                save=False,
            )
        d = g[g.prob8.notna()].copy()
        d.actual = (d.actual > 0) * 1.0
        scorer.panel(
            d,
            "appearance",
            arm,
            "priorprob",
            ["prob8"],
            ["case_id"],
            loss="brier",
            save=False,
        )
        rows.append(g)
    scorer.finish().to_csv(B / "rotation_scores.csv", index=False)
    save(pd.concat(rows), "rotations")
    save(
        pd.DataFrame(units, columns=TEAM + ["duration", "p1", "p2", "p3", "p4", "p5"]),
        "units",
    )


if __name__ == "__main__":
    run()
