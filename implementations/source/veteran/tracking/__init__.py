"""Point-in-time tracking, defensive matchups, action sequences and statistical RAPM."""

from pathlib import Path

CACHE = Path("var/tracking")
OUT = Path(__file__).parent / "results"
YEARS = range(2015, 2027)
BASE = Path("veteran/nbafeeds/baseline")
