"""Conditional unit hazards and co-presence links on assisted makes."""

import numpy as np
import pandas as pd
from .base import L, ROOT, V6, B, save


def run():
    rows = []
    edges = []
    priors = {}
    for y in range(2015, 2027):
        a = pd.read_parquet(ROOT / f"var/shotvalue/actions_{y}.parquet")
        a = a[a.shot.eq(1) & a.assisted.eq(1) & a.made_points.gt(0)]
        e = a.melt(
            id_vars=["actor", "team", "trusted", "game_id"],
            value_vars=L[:5],
            value_name="peer",
        )
        e = e[e.peer != e.actor]
        h = pd.read_parquet(V6.parent / f"pos_{y}.parquet").sort_values(
            ["game_id", "team", "source_row"]
        )
        for arm in ["full", "strict"]:
            u = e if arm == "full" else e[e.trusted]
            z = h if arm == "full" else h[h.trusted]
            q = u.groupby(["team", "peer", "actor"]).size().reset_index(name="links")
            q["share"] = q.links / q.groupby(["team", "peer"]).links.transform("sum")
            edges.append(q.assign(arm=arm, season=y))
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
                    event=np.r_[start[1:], False],
                )
            )[valid]
            g = obs.groupby(["age", "period"]).event.agg(["size", "sum"])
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

                rows.append(
                    [
                        arm,
                        y,
                        len(obs),
                        len(q),
                        len(u),
                        obs.event.mean(),
                        p,
                        brier(p),
                        brier(theta),
                        np.average(theta, weights=g["size"]),
                        len(z) / start.sum(),
                    ]
                )
            priors[arm] = g
        print(y)
    save(pd.concat(edges), "creation_links")
    pd.DataFrame(
        rows,
        columns="arm season n links exposures observed prior anchor score forecast length".split(),
    ).to_csv(B / "hazard.csv", index=False)


if __name__ == "__main__":
    run()
