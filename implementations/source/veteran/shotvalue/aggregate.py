"""Compress the action ledger to player-month and directional teammate summaries."""

import numpy as np
import pandas as pd
from . import LINE, CACHE


def month(year, arm):
    d = pd.read_parquet(CACHE / f"values_{arm}_{year}.parquet")
    d = d[d.valid & ((arm == "full") | d.trusted)].copy()
    d["month"] = d.available_at.dt.tz_convert("UTC").dt.strftime("%Y%m").astype(int)
    member = d[LINE].to_numpy(dtype=np.int64)
    actor = d.actor.to_numpy(dtype=np.int64)
    shots = d.shot.to_numpy(bool)
    first = d.opening.to_numpy(bool)
    created = d.created.to_numpy()
    xp = d.xpts.to_numpy()
    z = pd.DataFrame(
        dict(
            month=d.month,
            player_id=actor,
            seen=d.available_at,
            n=shots,
            xp=xp * shots,
            made=d.made_points,
            trip=first,
            net=created * first,
            realized=d.settled.to_numpy() * first,
            start=d.initial.to_numpy() * first,
            attempt=first & shots,
            choice=created * first * shots,
            loss=created * first * d.turnover.to_numpy(),
            foul=created * first * d.ft.to_numpy(),
            second=shots & ~first & d.inbound.notna(),
            free=d.ft & first,
            speed=shots & d.fast & first,
        )
    )
    g = z.groupby(["month", "player_id"], as_index=False).agg(
        {c: ("max" if c == "seen" else "sum") for c in z.columns[2:]}
    )
    g.to_parquet(CACHE / f"players_{arm}_{year}.parquet", index=False)
    # Four distinct directional observations per eligible teammate shot.
    keep = shots & d.inbound.notna().to_numpy()
    ctx = np.where(~first, 2, np.where(d.fast.to_numpy(), 0, 1))
    pairs = member[keep]
    ids = np.unique(pairs)
    a = actor[keep]
    peers = pairs[pairs != a[:, None]].reshape(-1, 4)
    assert not (peers == a[:, None]).any()
    times, t = np.unique(d.month.to_numpy()[keep], return_inverse=True)
    k = len(ids)
    code = ((t * 3 + ctx[keep]) * k + np.searchsorted(ids, a)) * k
    pair = (code[:, None] + np.searchsorted(ids, peers)).ravel()
    keys, loc = np.unique(pair, return_inverse=True)
    q, j = np.divmod(keys, k)
    h, i = np.divmod(q, k)
    mi, tier = np.divmod(h, 3)
    output = pd.DataFrame(
        dict(
            month=times[mi],
            ctx=tier,
            shooter=ids[i],
            peer=ids[j],
            n=np.bincount(loc),
            expected=np.bincount(loc, np.repeat(xp[keep], 4)),
        )
    )
    assert output.n.sum() == 4 * keep.sum()
    output.to_parquet(CACHE / f"partners_{arm}_{year}.parquet", index=False)


def run():
    for year in range(2015, 2027):
        for arm in ["full", "strict"]:
            month(year, arm)
        print(year, flush=True)


if __name__ == "__main__":
    run()
