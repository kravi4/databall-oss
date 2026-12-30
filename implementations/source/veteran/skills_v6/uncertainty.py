"""Forward residual distributions. No calibration before the first closed panel."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .base import B, require
from .features import ALL


def level(resid, alpha):
    a = np.sort(np.abs(resid))
    return a[min(len(a), int(np.ceil((len(a) + 1) * (1 - alpha)))) - 1]


def crps(resid, x):
    a = np.sort(resid)
    s = np.r_[0.0, a.cumsum()]
    k = a.searchsorted(x)
    n = len(a)
    return ((2 * k - n) * x + s[-1] - 2 * s[k]) / n - np.sum(
        (2 * np.arange(n) + 1 - n) * a
    ) / n**2


def support(t, h):
    v = t[ALL].fillna(0)
    m = v.mean()
    s = v.std().clip(lower=1e-4)
    x = ((v - m) / s).to_numpy()
    z = ((h[ALL].fillna(0) - m) / s).to_numpy()
    tree = cKDTree(x)
    scale = np.quantile(tree.query(x[:: max(1, len(x) // 2000)], k=6)[0][:, -1], 0.95)
    return tree.query(z, k=5)[0][:, -1] / max(scale, 0.001)


def run():
    summaries = []
    risk = []
    preds = []
    groups = []
    for r in (
        pd.read_csv(B / "comparisons.csv")
        .query("model=='incumbent.v6_joint'")
        .itertuples()
    ):
        g = pd.read_parquet(B / f"cases/{r.target}__{r.panel}.parquet")
        if r.loss == "binomial":
            continue
        for y in sorted(g.season.unique())[1:]:
            h = g[g.season == y].copy()
            t = g[(g.season < y) & (g.label_at < h.cutoff.min())]
            if len(t) < 30:
                continue
            ratio = support(t, h)
            out = h[["season", "case_id", "actual", "cutoff"]].assign(
                target=r.target,
                panel=r.panel,
                through=t.label_at.max(),
                distance=ratio,
                supported=h.used & (ratio <= 1),
            )
            require(out.through.lt(out.cutoff).all(), "calibration clock")
            for method in [r.reference, "v5_ensemble", "v6_joint"]:
                z = (t.actual - t[method]).to_numpy()
                e = (h.actual - h[method]).to_numpy()
                score = crps(z, e)
                for pct in [50, 80, 90, 95]:
                    alpha = 1 - pct / 100
                    q = level(z, alpha)
                    hit = np.abs(e) <= q
                    loss = 2 * q + 2 / alpha * np.maximum(0, np.abs(e) - q)
                    summaries.append(
                        [
                            r.target,
                            r.panel,
                            method,
                            y,
                            pct,
                            len(h),
                            len(t),
                            hit.mean(),
                            2 * q,
                            loss.mean(),
                            score.mean(),
                        ]
                    )
                    if method == "v6_joint":
                        out[f"lo{pct}"] = h[method] - q
                        out[f"hi{pct}"] = h[method] + q
                        if pct == 90:
                            for ok in [False, True]:
                                idx = out.supported.eq(ok).to_numpy()
                                if idx.any():
                                    groups.append(
                                        [
                                            r.target,
                                            r.panel,
                                            y,
                                            ok,
                                            idx.sum(),
                                            hit[idx].mean(),
                                            np.abs(e[idx]).mean(),
                                        ]
                                    )
                if method != "v6_joint":
                    continue
                out["point"] = h[method]
                for j, v in zip(
                    [5, 10, 25, 50, 75, 90, 95],
                    np.quantile(z, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]),
                ):
                    out["p" + str(j)] = h[method] + v
                out["predictive_mean"] = h[method] + z.mean()
                out["sd"] = z.std()
                out["positive"] = 1 - np.searchsorted(
                    np.sort(z), -h[method], side="right"
                ) / len(z)
                if r.target in ["wins", "surplus_m"]:
                    for start in range(0, len(h), 200):
                        sub = h.iloc[start : start + 200]
                        draws = sub[method].to_numpy()[:, None] + z
                        tail = np.sort(draws, axis=1)[
                            :, : int(np.ceil(0.1 * len(z)))
                        ].mean(1)
                        mean = draws.mean(1)
                        risk.append(
                            sub[
                                [
                                    "season",
                                    "player_id",
                                    "team_id",
                                    "move_date",
                                    "actual",
                                    "case_id",
                                    "rid",
                                ]
                            ].assign(
                                target=r.target,
                                panel=r.panel,
                                baseline=sub[r.reference],
                                mean=mean,
                                tail10=tail,
                                utility=0.75 * mean + 0.25 * tail,
                                positive=(draws > 0).mean(1),
                                evpi=np.maximum(draws, 0).mean(1) - np.maximum(mean, 0),
                                supported=out.loc[sub.index, "supported"],
                            )
                        )
            preds.append(out)
        print(r.target, r.panel, flush=True)
    pd.concat(preds, ignore_index=True).to_parquet(B / "intervals.parquet", index=False)
    pd.concat(risk, ignore_index=True).to_csv(B / "decisions.csv", index=False)
    pd.DataFrame(
        summaries,
        columns="target panel method season nominal n training coverage width interval_score crps".split(),
    ).to_csv(B / "interval_scores.csv", index=False)
    pd.DataFrame(
        groups, columns="target panel season supported n coverage90 mae".split()
    ).to_csv(B / "support_errors.csv", index=False)


if __name__ == "__main__":
    run()
