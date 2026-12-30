from veteran.skills_v7.base import B as V7, ROOT, TEAM, L, V5, V6, ARMS, require, digest  # noqa: F401
import json
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = ROOT / "var/skills_v8"
B = OUT / "bench"
PLAN = json.loads((HERE / "plan.json").read_text())
KEY = ["arm", "season", "player_id"]
M = ["quality", "pressure", "spacing", "security", "creation", "scale", "logit3"]
N = ["distance8", "match8", "stability8", "role8"]
ALL = M + N


def read(n):
    return pd.read_parquet(B / (n + ".parquet"))


def save(g, n):
    g.to_parquet(B / (n + ".parquet"), index=False)


def cases(t, p="strict"):
    g = pd.read_parquet(V7 / f"cases/{t}__{p}.parquet")
    assert g.case_id.eq(range(len(g))).all()
    return g
