from pathlib import Path
import duckdb
from warehouse.build import DB

ROOT = Path(__file__).parent
CACHE = Path("var/veteran/inputs")


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB), read_only=True) as db:
        db.execute("set threads=4; set timezone='UTC'; set memory_limit='3GB'")
        for f in ["features.sql", "impact.sql", "rotation.sql"]:
            db.execute((ROOT / f).read_text())
        for table in (
            "matchups",
            "style",
            "rotation",
            "incumbents",
            "lagged",
            "player_features",
            "features",
        ):
            db.execute(
                f"copy (select * from {table} order by all) to '{CACHE}/{table}.parquet' (format parquet)"
            )
            print(table, db.sql(f"select count(*) from {table}").fetchall(), flush=True)


if __name__ == "__main__":
    prepare()
