"""Shot quality, defensive attention, action value and contextual effects."""

from pathlib import Path

CACHE = Path("var/shotvalue")
OUT = Path(__file__).resolve().parent / "results"
COURT = Path("var/court")
RAPM = Path("var/statrapm")
PRIOR = OUT.parent.parent
KEY = ["move_date", "team_id", "arm"]
LINE = [f"o{i}" for i in range(1, 6)]
