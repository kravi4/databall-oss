"""Extract changes of team without using a destination appearance as linkage evidence."""

from pathlib import Path
import re
import unicodedata
import pandas as pd
import duckdb
from warehouse.build import DB
from ..benchmark import ROOT

DIR = Path(__file__).parent
CACHE = Path("var/veteran/expansion")
RESULTS = ROOT / "results"


def clean(text):
    return re.sub("[^a-z0-9]", "", unicodedata.normalize("NFKD", text).lower())


def parse(kind, text):
    compact = clean(text)
    if kind.startswith("Claimed"):
        if "claimed" not in compact or "waivers" not in compact:
            return None
        return (
            compact.split("claimed", 1)[1].split("onwaivers")[0].split("offwaivers")[0]
        )
    if any(
        term in compact
        for term in (
            "assigned",
            "resigned",
            "extension",
            "2nd10day",
            "second10day",
            "signandtrade",
            "signedandtraded",
            "headcoach",
        )
    ):
        return None
    if "signed" not in compact:
        return None
    name = compact.split("signed", 1)[1]
    return re.split(
        "toan?\\d*|asafreeagent|asamultiyear|toaone|foraremainder|forrestof|fortherest|totheremainder",
        name,
        1,
    )[0]


def extract(db):
    rows = []
    for (
        date,
        team,
        kind,
        text,
    ) in db.sql("""select transaction_date,team_id,transaction_type,description from transactions
        where transaction_type in ('Signed','Claimed','Claimed off Waivers') order by transaction_date,transaction_id""").fetchall():
        name = parse(kind, text)
        if name:
            rows.append(
                (date, team, "claim" if kind.startswith("Claimed") else "signing", name)
            )
    for date, team, player, origin in db.sql(
        "select move_date,to_team_id,player,from_team_id from movements where to_team_id is not null"
    ).fetchall():
        rows.append((date, team, "trade", clean(player), origin))
    return pd.DataFrame(
        [(*r, None) if len(r) == 4 else r for r in rows],
        columns=["event_date", "team_id", "kind", "name_key", "stated_origin"],
    ).drop_duplicates()


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB), read_only=True) as db:
        db.execute("set threads=4;set timezone='UTC';set memory_limit='3GB'")
        records = extract(db)
        db.register("records", records)
        for file in [
            ROOT / "features.sql",
            ROOT / "opportunity.sql",
            DIR / "population.sql",
        ]:
            db.execute(file.read_text())
        for name in [
            "new_targets",
            "candidates",
            "expanded",
            "sides",
            "calendar",
            "baseline",
            "team_windows",
            "incumbents_new",
            "player_windows",
        ]:
            db.execute(
                f"copy (select * from {name} order by all) to '{CACHE}/{name}.parquet' (format parquet)"
            )
        print(
            db.sql(
                "select kind,decision,count(*) from candidates group by all order by all"
            ).fetchall()
        )
        print(
            db.sql(
                "select mechanism,count(*),countif(horizon=25),count(distinct season) from expanded group by all"
            ).fetchall()
        )


if __name__ == "__main__":
    prepare()
