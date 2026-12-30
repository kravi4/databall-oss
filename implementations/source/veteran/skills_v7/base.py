from pathlib import Path
import json
import pandas as pd
from veteran.validation.snapshot import require as require, digest
from veteran.validation.run import check
from veteran.skills_v5.data import V1, V2, V3, V4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "var/skills_v7"
V5 = ROOT / "var/skills_v5/bench"
V6 = ROOT / "var/skills_v6/bench"
B = OUT / "bench"
Y = range(2015, 2027)
ARMS = ["full", "strict"]
TEAM = ["arm", "season", "team_id", "move_date"]
L = [f"{p}{j}" for p in "od" for j in range(1, 6)]
PLAN = json.loads((HERE / "plan.json").read_text())


def frame(name):
    return pd.read_parquet(OUT / (name + ".parquet"))


def save(g, name):
    g.to_parquet(OUT / (name + ".parquet"), index=False)


def register():
    OUT.mkdir(exist_ok=True, parents=True)
    for f in [V1, V2, V3, V4, V5, V6]:
        check(f)
    plan = {
        "plan": PLAN,
        "digest": digest(HERE / "plan.json"),
        "parents": [digest(f / "release.json") for f in [V1, V2, V3, V4, V5, V6]],
    }
    path = OUT / "lock.json"
    if path.exists():
        require(json.loads(path.read_text()) == plan, "plan changed")
    else:
        path.write_text(json.dumps(plan, indent=2))
    c = pd.read_csv(V5 / "coverage.csv")
    print(c.groupby("arm")[["games", "possessions"]].sum())
    print(pd.read_csv(V5 / "primary.csv").query("scope=='incumbent'")[["target", "n"]])


if __name__ == "__main__":
    register()
