# ruff: noqa: F401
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
OUT = ROOT / "var/skills_v10"
B = OUT / "bench"
PLAN = json.loads((HERE / "plan.json").read_text())
assert PLAN == json.loads((B / "lock.json").read_text())
T = "stop10 rim10 arc10 foul10 pressure10 board10 assist10 match10".split()
U = "avail10 trend10 start10 fatigue10 continuity10".split()
V = "risk10 floor10".split()
ALL = T + U + V


def read(k):
    return pd.read_parquet(B / (k + ".parquet"))


def save(g, k):
    g.to_parquet(B / (k + ".parquet"), index=False)


def csv(g, k):
    g.to_csv(B / (k + ".csv"), index=False)
