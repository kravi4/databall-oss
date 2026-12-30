"""Hold the schedule and historical ratings fixed when changing the roster."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .impact import read, CACHE, history
from .rotation import pairs, simulate
from .transfer import RESULTS


@threadpool_limits.wrap(limits=1)
def scenarios(sample):
    games, rosters, movers = map(read, ["matchups", "incumbents", "player_features"])
    profiles = pd.read_parquet(CACHE.parent / "profiles.parquet")
    arrivals = pd.read_csv(
        RESULTS / "integrated_players.csv",
        parse_dates=["move_date"],
        usecols=["move_date", "arm", "player_id", "expected_min"],
    )
    records = []
    for (year, stamp, arm), group in sample.groupby(["season", "move_date", "arm"]):
        date = stamp.date()
        cutoff = group.cutoff.iloc[0]

        def at(df):
            return df[(df.arm == arm) & (df.move_date == date)]

        g = history(games, year, date, cutoff, arm)
        p = at(profiles).set_index("player_id")
        moves = at(movers).set_index("player_id").copy()
        demand = (
            arrivals[(arrivals.move_date == stamp) & (arrivals.arm == arm)]
            .set_index("player_id")
            .expected_min
        )
        r = at(rosters)
        if (
            (r.last_seen >= cutoff).any()
            or (p.cutoff != cutoff).any()
            or g.n.sum() != group.possessions.iloc[0]
        ):
            raise ValueError("Invalid scenario cutoff")
        matrices = pairs(g, p)
        for row in group.itertuples():
            roster = r[r.team_id == row.team_id].set_index("player_id")
            for scale in (0.5, 1.0, 1.5):
                moves.loc[demand.index, "workload"] = (scale * demand).clip(upper=42)
                stats, mins, _ = simulate(row.team_id, row, roster, moves, p, matrices)
                rating = (
                    p.loc[mins.player_id, ["off", "defense"]].sum(axis=1).to_numpy()
                )
                before = mins.before.to_numpy() @ rating / 48
                after = mins.after.to_numpy() @ rating / 48
                if not np.isclose(
                    after - before, stats["rotation_off"] + stats["rotation_def"]
                ):
                    raise ValueError("Rotation decomposition mismatch")
                records.append(
                    dict(
                        season=year,
                        move_date=stamp,
                        team_id=row.team_id,
                        arm=arm,
                        demand_scale=scale,
                        keep_rapm=before,
                        deal_rapm=after,
                        minutes_before=mins.before.sum(),
                        minutes_after=mins.after.sum(),
                        **stats,
                    )
                )
        if arm == "strict":
            print(year, date, flush=True)
    return pd.DataFrame(records)


if __name__ == "__main__":
    from .compare import load_sample

    scenarios(load_sample()).to_csv(
        RESULTS / "value_scenarios.csv", index=False, float_format="%.9f"
    )
