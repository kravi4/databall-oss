import os

# ruff: noqa: F401
from veteran.skills_v12.base import (
    B as V12,
    read as parent,
    V5,
    V6,
    TEAM,
    L,
    KEY,
    ROOT,
    ARMS,
    require,
    digest,
    old,
    pd,
    json,
    Path,
)

HERE = Path(__file__).parent
OUT = ROOT / "var" / os.environ.get("DATABALL_V13_OUTPUT", "skills_v13")
B = OUT / "bench"
PLAN = json.loads((HERE / "plan.json").read_text())
assert (
    PLAN == json.loads((B / "lock.json").read_text())
    and digest(V12 / "release.json") == PLAN["parent"]
)
T = "off13 def13 sos13 arc13 rim13 ball13".split()
U = "role13 curve13 depth13".split()
V = "pair13 spread13 synergy13".split()
ALL = T + U + V


def save(g, k):
    g.to_parquet(B / (k + ".parquet"), index=False, compression="zstd")


def csv(g, k):
    g.to_csv(B / (k + ".csv"), index=False)


def read(k):
    return pd.read_parquet(B / (k + ".parquet"))


def cases(k):
    a = parent("cases/" + k)
    b = read("cases/" + k)
    assert a.case_id.equals(b.case_id)
    return pd.concat([a, b.drop(columns="case_id")], axis=1)
