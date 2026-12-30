"""Exploratory selection on completed deals only. No counterfactual payoff."""

import pandas as pd
import numpy as np
from .base import B, require


def run():
    g = pd.read_parquet(B / "risk.parquet").query("target=='surplus_m'").copy()
    require((g.through < g.cutoff).all(), "decision clock")
    rows = []
    for (panel, method), f in g.groupby(["panel", "method"]):
        require(
            f.actual.notna().all() and (f["mean"] >= f["tail"] - 1e-9).all(), "tail"
        )
        for penalty in [0, 0.10, 0.25, 0.50, 1.0]:
            u = (1 - penalty) * f["mean"] + penalty * f["tail"]
            h = f[u > 0]
            v = f[u <= 0]
            # Ratio of pooled sums in paired season cluster draws
            a = (
                f.assign(selected=(u > 0).astype(int), value=f.actual * (u > 0))
                .groupby("season")[["selected", "value"]]
                .sum()
                .to_numpy()
            )
            k = np.random.default_rng(7401).integers(len(a), size=(10000, len(a)))
            n, s = a[k].sum(axis=1).T
            ci = (
                np.quantile(s[n > 0] / n[n > 0], [0.025, 0.975])
                if any(n > 0)
                else [np.nan, np.nan]
            )
            rows.append(
                [
                    panel,
                    method,
                    penalty,
                    len(f),
                    len(h),
                    len(v),
                    h.actual.mean(),
                    *ci,
                    (h.actual <= 0).mean(),
                    v.actual.mean(),
                    int((n == 0).sum()),
                ]
            )
    pd.DataFrame(
        rows,
        columns="panel method penalty n flagged abstain mean_label low high nonpositive other_mean empty_draws".split(),
    ).to_csv(B / "decisions.csv", index=False)


if __name__ == "__main__":
    run()
