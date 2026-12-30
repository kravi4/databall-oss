# ruff: noqa: F401
from veteran.skills_v11.base import B as V11, read as parent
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
OUT = ROOT / "var/skills_v12"
B = OUT / "bench"
PLAN = json.loads((HERE / "plan.json").read_text())
assert PLAN == json.loads((B / "lock.json").read_text())

T = "attack12 stop12 space12 deny12".split()
U = "repeat12 counter12 role12 fatigue12".split()
V = "depth12 lift12".split()
ALL = T + U + V


def read(k):
    return pd.read_parquet(B / (k + ".parquet"))


def save(g, k):
    g.to_parquet(B / (k + ".parquet"), index=False)


def csv(g, k):
    g.to_csv(B / (k + ".csv"), index=False)
