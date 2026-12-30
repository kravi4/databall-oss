import sys, shutil
from pathlib import Path
import duckdb
from . import baseline

here = Path(__file__).parent


def start(out):
    if shutil.disk_usage(".").free < 5 * 2**30:
        raise ValueError("Less than 5 GiB free")
    out.mkdir(parents=True, exist_ok=False)
    db = duckdb.connect(str(out / "history.duckdb"))
    db.execute(
        "set timezone='UTC'; set threads=3; set memory_limit='2GB'; attach 'var/databall.duckdb' as h (read_only); create macro norm(n) as regexp_replace(lower(strip_accents(n)),'[^a-z0-9]','','g')"
    )
    for table in [
        "roster_evidence",
        "movement_review",
        "salaries",
        "reports",
        "trade_legs",
        "games",
        "movements",
    ]:
        db.execute(f"create temp view {table} as from h.main.{table}")
    db.execute("create macro clean_name(n) as norm(n)")
    baseline.reproduce(db, out)
    db.execute((here / "graph.sql").read_text())
    print("graph ready")
    db.close()


if __name__ == "__main__":
    start(Path(sys.argv[1]))
