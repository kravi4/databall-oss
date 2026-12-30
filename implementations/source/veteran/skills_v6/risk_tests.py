"""Post-hoc tests clustered by season, simultaneous across 6 distribution pairs."""

import numpy as np
import pandas as pd
from .base import B, require
from veteran.validation.score import designs, holm


def run():
    a = pd.read_parquet(B / "conditional_risk.parquet")
    rows = []
    for (target, model), g in a.groupby(["target", "model"]):
        for key in ["crps", "interval_score", "width", "covered"]:
            f = g.pivot(index=["season", "rid"], columns="style", values=key)
            require(f.notna().all().all(), "paired risk")
            t = f.groupby("season").agg(["sum", "size"])
            n = len(t)
            m, s = designs(n, 10000, 619)
            fold = (f.local - f["all"]).groupby("season").mean().to_numpy()
            delta = (
                m
                @ (t.local["sum"] - t["all"]["sum"]).to_numpy()
                / (m @ t.local["size"].to_numpy())
            )
            prob = np.mean(abs(s @ fold) >= abs(fold.sum()) - 1e-12)
            rows.append(
                [
                    target,
                    model,
                    key,
                    len(f),
                    n,
                    f["all"].mean(),
                    f.local.mean(),
                    *np.quantile(delta, [0.025, 0.975]),
                    (fold < 0).sum(),
                    prob,
                ]
            )
    z = pd.DataFrame(
        rows,
        columns="target model metric n seasons pooled local low_delta high_delta seasons_lower p".split(),
    )
    z["holm24"] = holm(z.p)
    z.to_csv(B / "risk_tests.csv", index=False)
    print(z[z.metric == "crps"].to_string(index=False))


if __name__ == "__main__":
    run()
