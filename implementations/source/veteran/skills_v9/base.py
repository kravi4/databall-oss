# ruff: noqa: F401
from veteran.skills_v8.base import (
    V5,
    V6,
    TEAM,
    L,
    ARMS,
    require,
    digest,
    KEY,
    B as V8,
    ROOT,
)  # noqa: F401
import pandas as pd
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = ROOT / "var/skills_v9"
B = OUT / "bench"
PLAN = json.loads((HERE / "plan.json").read_text())
assert PLAN == json.loads((B / "lock.json").read_text())
Q = "chance active rate covariance elasticity usage_response feedback volatility".split()
S = "epv9 prevention9 touches9 spacing9 continuation9".split()
ALL = Q + S


def save(g, k):
    g.to_parquet(B / (k + ".parquet"), index=False)


def read(k):
    return pd.read_parquet(B / (k + ".parquet"))


def old(k):
    return pd.read_parquet(V8 / (k + ".parquet"))
