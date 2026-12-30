"""Pair effects, possession transitions and historical SportVU validation."""

from pathlib import Path

CACHE = Path("var/court")
OUT = Path(__file__).resolve().parent / "results"
SRC = OUT.parent.parent / "statrapm" / "results"
OLD = Path("var/statrapm")
