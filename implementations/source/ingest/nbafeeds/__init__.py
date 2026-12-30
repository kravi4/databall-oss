"""Read-only NBA clients and local archives for the Databall modeling pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VAR = ROOT / "var"
BASE = VAR / "nbafeeds"
PROVIDERS = ("balldontlie", "statyx")


def private(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path
