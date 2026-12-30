# ruff: noqa: F401
from veteran.skills_v10.base import B as V10, read as parent
from veteran.skills_v9.base import (
    B as V9,
    V8,
    V5,
    V6,
    TEAM,
    L,
    ARMS,
    ROOT,
    require,
    digest,
    KEY,
    read as prior,
    old,
)
from pathlib import Path
import json
import pandas as pd

HERE = Path(__file__).parent
OUT = ROOT / "var/skills_v11"
B = OUT / "bench"
PLAN = json.loads((HERE / "plan.json").read_text())
assert PLAN == json.loads((B / "lock.json").read_text())

T = "quick11 set11 context11 rimshare11".split()
U = "active11 load11 recovery11 coach11".split()
V = "down11 upside11 rate11 stable11".split()
ALL = T + U + V


def read(k):
    return pd.read_parquet(B / (k + ".parquet"))


def save(g, k):
    g.to_parquet(B / (k + ".parquet"), index=False)


def csv(g, k):
    g.to_csv(B / (k + ".csv"), index=False)
