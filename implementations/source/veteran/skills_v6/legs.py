import pandas as pd
from .base import ROOT, require


def attach_legs(g):
    a = pd.read_csv(ROOT / "veteran/results/returns_players.csv")
    a["rid"] = -a.leg - 1
    a["cutoff"] = pd.to_datetime(a.day, utc=True)
    a["team_id"] = a.dst
    keys = ["rid", "season", "arm", "cutoff", "player_id", "team_id"]
    z = g.merge(
        a[keys + ["phase", "player", "lag_cost", "lag_rate", "fraction"]],
        on=keys,
        how="left",
        validate="1:1",
    )
    require(z.phase.notna().all(), "trade leg linkage")
    return z.rename(columns={"player": "display_name"})
