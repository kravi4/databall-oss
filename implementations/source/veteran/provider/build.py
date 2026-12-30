from pathlib import Path
import pandas as pd
import duckdb
from ..shotvalue.evaluate import inputs
from ..returns.base import load
from ..expansion.benchmark import population

OUT = Path(__file__).parent / "results"


def build():
    players, _ = inputs()
    returns = load("players")
    teams, _ = population()
    frames = []
    for kind, x, day in [
        ("player", players, "move_date"),
        ("team", teams, "move_date"),
        ("value", returns, "day"),
    ]:
        z = x[["arm", "season"]].copy()
        z["team_id"] = x["dst" if kind == "value" else "team_id"]
        z["player_id"] = x.player_id if kind != "team" else None
        z["at_time"] = pd.to_datetime(x[day], utc=True).dt.floor("D")
        z["kind"] = kind
        z["rowid_key"] = x.rid if kind == "player" else x.leg if kind == "value" else 0
        z["player_id"] = z.player_id.astype("Int64")
        frames.append(z)
    r = pd.concat(frames, ignore_index=True)
    r["player_id"] = r.player_id.astype("Int64")
    r["i"] = r.index
    with duckdb.connect("var/databall.duckdb", read_only=True) as db:
        db.execute("set threads=3;set memory_limit='2GB';set timezone='UTC'")
        db.register("requests", r)
        db.execute(Path(__file__).with_name("features.sql").read_text())
        data = db.execute("select * from features order by i").df()
        print(db.execute("select arm,count(*) from links group by 1").fetchall())
    assert (
        len(data) == len(r)
        and (data.latest_source.isna() | (data.latest_source < data["at_time"])).all()
    )
    data.to_parquet(OUT / "features.parquet", index=False)
    cov = data.groupby(["kind", "arm", "season"])[
        ["attempts", "reports", "prop_games", "priced"]
    ].count()
    cov["rows"] = data.groupby(["kind", "arm", "season"]).size()
    cov.to_csv(OUT / "coverage.csv")
    print(cov.loc["player", "full", :].to_string())


if __name__ == "__main__":
    build()
