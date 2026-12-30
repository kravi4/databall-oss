"""Destination estimate when no projected rotation exists at the acquisition date."""

import pandas as pd
import numpy as np
from .roster import PKEY, net
from .model import ALL, load
from .data import OUT, V4, attach, require


def main():
    player = pd.read_parquet(OUT / "player.parquet")
    p = pd.read_parquet(OUT / "profiles.parquet")
    obs = pd.read_parquet(OUT / "observed.parquet")
    requests = pd.concat(
        [
            pd.read_parquet(f, columns=PKEY + ["released"])
            for f in (V4 / "cases").glob("*.parquet")
            if not any(s in f.name for s in ["net_rating", "original_trade"])
        ],
        ignore_index=True,
    )
    missing = (
        requests[~requests.released][PKEY]
        .drop_duplicates()
        .merge(player, on=PKEY, how="left", validate="1:1")
    )
    missing = missing[missing.pair.isna()].copy()
    rows = []
    for (arm, y), a in missing.groupby(["arm", "season"]):
        g = obs if arm == "full" else obs[obs.trusted]
        g = g[(g.season >= y - 2) & (g.season <= y)]
        model, x, meta = load(p, y, arm)
        require(pd.Timestamp(meta["through"]) < a.move_date.min(), "cutoff")
        for (stamp, team), b in a.groupby(["snapshot", "team_id"]):
            old = g[(g.team_id == team) & (g.available_at < stamp)]
            old = old[old.game_date.isin(old.game_date.drop_duplicates().nlargest(10))]
            top = old.groupby("player_id").minutes.sum().nlargest(5)
            if (top > 0).sum() < 5:
                continue
            b = b.copy()
            b[["x0", "x1", "x2", "x3"]] = np.stack(
                [top.index[top.index != k].to_numpy()[:4] for k in b.player_id]
            )
            ix = attach(b, p, ["player_id", "x0", "x1", "x2", "x3"])
            v = net(model, x, ix)
            mask = (ix[:, 0] > 0) & ((ix > 0).sum(1) >= 4)
            ix[:, 0] = 0
            b[ALL] = v - net(model, x, ix)
            rows.append(b.loc[mask, PKEY + ALL])
    z = pd.concat(
        [player.assign(source="rotation"), pd.concat(rows).assign(source="prior_unit")],
        ignore_index=True,
    )
    require(not z.duplicated(PKEY).any(), "duplicate")
    z.to_parquet(OUT / "players.parquet", index=False)
    print(z.source.value_counts())


if __name__ == "__main__":
    main()
