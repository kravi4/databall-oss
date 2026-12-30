"""Lagged rank calibration of central intervals under drift. No exchangeability guarantee."""

import numpy as np
import pandas as pd
from .base import B, read


def run():
    d = read("risk")
    rows = []
    for (name, panel), u in d.groupby(["target", "panel"]):
        f = read(f"cases/{name}__{panel}")
        for method, g in u[u.method.isin(["quantile", "local"])].groupby("method"):
            g = g.merge(f[["rid", "label_at"]], on="rid", validate="1:1")
            # Calibrate a central symmetric interval about each empirical mean.
            for year in range(2020, 2027):
                h = g[g.season == year]
                t = g[(g.season < year) & (g.label_at < h.cutoff.min())]
                if len(t) < 30:
                    continue
                for k in [50, 80, 90, 95]:
                    alpha = 1 - k / 100
                    rank = int(np.ceil((len(t) + 1) * (1 - alpha)))
                    if rank > len(t):
                        continue
                    errors = (t.actual - t["mean"]).abs() - t["width" + str(k)] / 2
                    correction = np.sort(errors)[rank - 1]
                    for adjusted in [0, 1]:
                        radius = np.maximum(
                            0, h["width" + str(k)] / 2 + adjusted * correction
                        )
                        error = (h.actual - h["mean"]).abs()
                        interval = 2 * radius + 2 / alpha * np.maximum(
                            0, error - radius
                        )
                        rows.append(
                            [
                                name,
                                panel,
                                method,
                                year,
                                k,
                                adjusted,
                                len(t),
                                len(h),
                                t.label_at.max(),
                                h.cutoff.min(),
                                correction,
                                (error <= radius).mean(),
                                2 * radius.mean(),
                                interval.mean(),
                            ]
                        )
    a = pd.DataFrame(
        rows,
        columns="target panel method season nominal adjusted train n closed cutoff correction covered width interval".split(),
    )
    assert (a.closed < a.cutoff).all()
    a.to_csv(B / "calibration_folds.csv", index=False)
    for k in ["covered", "width", "interval"]:
        a[k] *= a.n
    z = a.groupby(["target", "panel", "method", "nominal", "adjusted"])[
        ["n", "covered", "width", "interval"]
    ].sum()
    z[["covered", "width", "interval"]] = z[["covered", "width", "interval"]].div(
        z.n, axis=0
    )
    z.to_csv(B / "lagged_coverage.csv")


if __name__ == "__main__":
    run()
