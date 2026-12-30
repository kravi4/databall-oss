"""Walk-forward empirical mixture calibrated exclusively on earlier scored errors."""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from veteran.skills_v6.legs import attach_legs
from veteran.validation.score import designs, holm
from .base import B, ROOT, V6, require


def distribution(draws, w, y):
    order = np.argsort(draws)
    x = draws[order]
    w = w[order] / sum(w)
    c = w.cumsum()
    crps = (w @ abs(x - y)) - w @ (x * (2 * c - w - 1))
    q = x[np.searchsorted(c, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])]
    lo, hi = q[0], q[-1]
    p = np.clip(w @ (x > 0), 0.0, 1.0)
    tail = x @ np.minimum(w, np.maximum(0.1 - c + w, 0)) / 0.1
    return [
        crps,
        hi - lo + 20 * max(0, lo - y, y - hi),
        float(lo <= y <= hi),
        hi - lo,
        p,
        (p - (y > 0)) ** 2,
        w @ x,
        tail,
        1 / (w @ w),
        *q,
    ]


def run():
    p = pd.read_csv(ROOT / "veteran/results/projection_players.csv")
    ref = pd.read_csv(B / "comparisons.csv")
    allrows = []
    for r in ref[
        (ref.model == "incumbent.v7_joint")
        & ref.target.isin(["wins", "relocation", "surplus_m"])
    ].itertuples():
        f = pd.read_parquet(B / f"cases/{r.target}__{r.panel}.parquet")
        if r.target == "relocation":
            cols = [
                "prior_min",
                "age_input",
                "injury_games",
                "play_share",
                "role_min",
                "prior_price",
            ]
            keys = ["rid", "season", "arm", "player_id", "team_id"]
            f = f.merge(p[keys + cols], on=keys, how="left", validate="1:1")
        else:
            f = attach_legs(f)
            cols = ["lag_rate", "lag_cost", "fraction"]
        cols += ["h_support", r.reference]
        for y in range(2019, 2027):
            h = f[f.season == y]
            t = f[(f.season < y) & (f.label_at < h.cutoff.min())]
            if len(t) < 30:
                continue
            m = t[cols].fillna(0)
            mean = m.mean()
            sd = m.std().clip(lower=0.001)
            x = ((m - mean) / sd).clip(-4, 4)
            u = ((h[cols].fillna(0) - mean) / sd).clip(-4, 4)
            nn = NearestNeighbors(n_neighbors=min(100, len(t))).fit(x)
            distances, idx = nn.kneighbors(u)
            radius = np.median(nn.kneighbors(x, n_neighbors=min(101, len(t)))[0][:, -1])
            for i, (_, a) in enumerate(h.iterrows()):
                local = idx[i]
                d = distances[i, -1]
                alpha = min(0.9, 0.8 * radius / max(d, 0.001))
                wt = np.full(len(t), (1 - alpha) / len(t))
                wt[local] += alpha / len(local)
                for name, model in [
                    ("local", r.reference),
                    ("pooled", r.reference),
                    ("mix", r.reference),
                    ("joint", "v7_joint"),
                ]:
                    w = wt.copy()
                    if name == "local":
                        w[:] = 0
                        w[local] = 1 / len(local)
                    if name == "pooled":
                        w[:] = 1 / len(t)
                    draws = a[model] + (t.actual - t[model]).to_numpy()
                    metrics = distribution(draws, w, a.actual)
                    allrows.append(
                        [
                            r.target,
                            r.panel,
                            name,
                            y,
                            a.rid,
                            a.player_id,
                            a.team_id,
                            a.cutoff,
                            t.label_at.max(),
                            a.actual,
                            a[model],
                            alpha,
                            *metrics,
                        ]
                    )
    z = pd.DataFrame(
        allrows,
        columns="target panel method season rid player_id team_id cutoff through actual anchor alpha crps interval covered width positive brier mean tail ess p05 p10 p25 p50 p75 p90 p95".split(),
    )
    require((z.through < z.cutoff).all(), "risk clock")
    z["utility"] = 0.75 * z["mean"] + 0.25 * z["tail"]
    z.to_parquet(B / "risk.parquet", index=False)
    old = pd.read_parquet(V6 / "conditional_risk.parquet").query(
        "style=='local' and model!='v6_joint'"
    )
    g = z.query("panel=='strict' and method=='local'").merge(
        old, on=["target", "season", "rid"], validate="1:1"
    )
    require(len(g) == len(old), "v6 support")
    for k in ["crps", "positive", "actual"]:
        np.testing.assert_allclose(g[k + "_x"], g[k + "_y"], atol=1e-7)
    results = []
    for (target, panel), block in z.groupby(["target", "panel"]):
        for metric in ["crps", "interval", "covered", "width", "brier"]:
            v = block.pivot(index=["season", "rid"], columns="method", values=metric)
            for name in ["pooled", "mix", "joint"]:
                change = (
                    (v[name] - v.local).groupby("season").agg(["sum", "size", "mean"])
                )
                m, s = designs(len(change), 10000, 7401)
                diff = m @ change["sum"].to_numpy() / (m @ change["size"].to_numpy())
                delta = change["mean"].to_numpy()
                results.append(
                    [
                        target,
                        panel,
                        metric,
                        name,
                        len(v),
                        v.local.mean(),
                        v[name].mean(),
                        *np.quantile(diff, [0.025, 0.975]),
                        (delta < 0).sum(),
                        np.mean(abs(s @ delta) >= abs(delta.sum()) - 1e-12),
                    ]
                )
    out = pd.DataFrame(
        results,
        columns="target panel metric method n reference candidate low high years_lower p".split(),
    )
    out["holm90"] = holm(out.p)
    sel = (out.metric == "crps") & (out.panel == "strict") & (out.method == "mix")
    out.loc[sel, "holm3"] = holm(out.loc[sel, "p"])
    out.to_csv(B / "risk_scores.csv", index=False)
    print(out[sel].to_string(index=False))


if __name__ == "__main__":
    run()
