"""Align trades with the next regular season, without post-trade roster selection."""

from pathlib import Path
import duckdb
import pandas as pd
import numpy as np
from warehouse.build import DB
from ..market.build import RESULTS, read

HERE = Path(__file__).parent


def run():
    with duckdb.connect(str(DB), read_only=True) as db:
        db.execute("set timezone='UTC'; set threads=3")
        db.execute(
            (HERE.parent / "features.sql")
            .read_text()
            .split("create temp table legs")[0]
        )
        dates = db.sql(
            "select season,min(game_date) opener,max(game_date) last_game from tg group by season order by 1"
        ).df()
        dates = dates.merge(
            pd.read_csv(HERE / "drafts.csv", parse_dates=["start"]), on="season"
        )
        dates["last_game"] = dates.last_game.astype("datetime64[ns]")
        deals = read("franchise_deals").rename(columns={"season": "fiscal_season"})
        deals["day"] = pd.to_datetime(deals.day)
        deals = pd.merge_asof(
            deals.sort_values("day"),
            dates,
            left_on="day",
            right_on="last_game",
            direction="forward",
        )
        assert deals.season.notna().all()
        deals["season"] = deals.season.astype(int)
        deals["phase"] = np.select(
            [
                (deals.day - deals.start).dt.days.between(0, 1),
                deals.day < deals.opener,
                (
                    deals.day - pd.to_datetime(deals.season.astype(str) + "-02-01")
                ).dt.days.between(0, 59),
            ],
            ["draft", "offseason", "deadline"],
            default="other",
        )
        deals.to_csv(RESULTS / "intel_deals.csv", index=False)
        print(deals.groupby(["season", "phase"]).size().unstack(), flush=True)
        legs = (
            read("franchise_legs")
            .drop(columns="day")
            .merge(
                deals[["trade_id", "season", "phase", "day"]],
                on="trade_id",
                validate="many_to_one",
            )
        )
        # Repair the self-loop using the independent last team recorded before the deal.
        legs["raw_src"] = legs.src
        origin = (
            read("expanded_events")
            .query(
                "name_key=='anthonydavis' and event_date=='2019-07-06' and decision=='origin_conflict'"
            )
            .from_team_id.item()
        )
        legs.loc[
            (legs.trade_id == "19-22")
            & (legs.player_id == 203076)
            & (legs.src == legs.dst),
            "src",
        ] = int(origin)
        assert not legs.src.eq(legs.dst).any()
        legs["leg"] = np.arange(len(legs))
        db.register("legs_in", legs)
        db.execute((HERE / "data.sql").read_text())
        for key in ["players", "states"]:
            df = db.sql("select * from " + key + " order by all").df()
            df.to_parquet(RESULTS / f"intel_{key}.parquet", index=False)
            print(key, df.shape, flush=True)


if __name__ == "__main__":
    run()
