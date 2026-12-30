"""Conditional unit hazards and co-presence links on assisted makes."""

import numpy as np
import pandas as pd
from .base import L, V6, B, save


def run():
    rows = []
    detail = {}
    paths = []
    priors = {}
    for y in range(2015, 2027):
        h = pd.read_parquet(V6.parent / f"pos_{y}.parquet").sort_values(
            ["game_id", "team", "source_row"]
        )
        for arm in ["full", "strict"]:
            z = h if arm == "full" else h[h.trusted]
            x = np.sort(z[L[:5]].to_numpy(), axis=1)
            start = (
                np.r_[True, (x[1:] != x[:-1]).any(1)]
                | ~z.duplicated(["game_id", "team"]).values
            )
            duration = z.groupby(start.cumsum()).cumcount() + 1
            valid = z.duplicated(["game_id", "team"], keep="last")
            obs = pd.DataFrame(
                dict(
                    age=duration.clip(upper=20),
                    period=z.q.clip(upper=4),
                    clock=(z.end_sec.clip(0, 720) // 120).astype(int),
                    team=z.team,
                    event=np.r_[start[1:], False],
                )
            )[valid]
            g = obs.groupby(["age", "period"]).event.agg(["size", "sum"])
            grouped = obs.groupby(["age", "period", "clock"]).event.agg(["size", "sum"])
            if y >= 2018:
                t = priors[arm]
                p = t["sum"].sum() / t["size"].sum()
                theta = (
                    ((t["sum"] + 50 * p) / (t["size"] + 50)).reindex(g.index).fillna(p)
                )

                def brier(v):
                    return (g["sum"] * (1 - 2 * v) + g["size"] * v * v).sum() / g[
                        "size"
                    ].sum()

                q = detail[arm].reindex(grouped.index).fillna(0)
                base = theta.reindex(grouped.index.droplevel("clock")).to_numpy()
                pred = (q["sum"].values + 100 * base) / (q["size"].values + 100)
                score = (
                    grouped["sum"] * (1 - 2 * pred) + grouped["size"] * pred**2
                ).sum() / len(obs)
                rows.append(
                    [
                        arm,
                        y,
                        len(obs),
                        obs.event.mean(),
                        brier(p),
                        brier(theta),
                        score,
                        np.average(pred, weights=grouped["size"]),
                    ]
                )
                paths.append(
                    grouped.reset_index().assign(arm=arm, season=y, hazard=pred)
                )
            priors[arm] = g
            detail[arm] = grouped
        print(y)
    save(pd.concat(paths), "stints")
    pd.DataFrame(
        rows, columns="arm season n observed anchor previous score forecast".split()
    ).to_csv(B / "hazard.csv", index=False)


if __name__ == "__main__":
    run()
