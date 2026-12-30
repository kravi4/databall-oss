from veteran.skills_v10.base import B as P, ROOT, V9, prior, read, digest
from veteran.skills_v7.base import V1, V2, V3, V4, V5, V6, B as V7
from veteran.skills_v9.base import V8
from veteran.validation.run import check
import pandas as pd
import numpy as np
import json
import duckdb

out = ROOT / "var/skills_v11/bench"
assert not (out / "release.json").exists()
rows = []


def test(name, x, goal, n, tol=0.00001):
    assert abs(x - goal) < tol, (name, x, goal)
    rows.append((name, x, goal, n))


for i, p in enumerate([V1, V2, V3, V4, V5, V6, V7, V8, V9, P], 1):
    print(i, len(check(p)["hashes"]))
for k, h in json.loads((P / "registration.json").read_text())["inputs"][
    "files"
].items():
    assert digest(ROOT / k) == h, k
for k, h in json.loads((ROOT / "papers/manifest.json").read_text()).items():
    if k[:3].isdigit() and int(k[:3]) <= 19:
        assert digest(ROOT / "papers" / k) == h, k
for k in sorted((ROOT / "papers").glob("01[5-9]-*/evidence.json")):
    for path, h in json.loads(k.read_text()).items():
        assert digest(ROOT / path) == h, path
for z in pd.read_csv(P / "primary.csv").itertuples():
    g = read(f"cases/{z.target}__{z.panel}")
    for name, goal in [(z.reference, z.base), ("v10_joint", z.score)]:
        test(
            z.target + "_" + z.scope + "_" + name,
            np.average(
                (g.actual - g[name]) ** 2,
                weights=None if z.weight == "case" else g[z.weight],
            )
            ** 0.5,
            goal,
            len(g),
        )
v = ROOT / "papers/019-reconstruction/tables"
s = pd.read_csv(v / "scores.csv").query("group=='All'").set_index("model")
for k in ["v17", "v21"]:
    test(k, s.loc[k, "success"], 5, s.loc[k, "spans"])
    assert s.loc[k, "clips"] == 84 and s.loc[k, "spans"] == 80
    e = pd.read_csv(v / "common.csv").set_index("model")
    test(
        k + " disagreement",
        e.loc[k, "assignment"],
        0.498 if k == "v21" else 0.4386,
        e.loc[k, "frames"],
        0.00011,
    )
test("lost hits", s.loc["v17", "hits"] - s.loc["v21", "hits"], 2603, 84)
g = read("official_games").query("arm=='strict'").sort_values(["game_id", "team"])
for k, a in zip(
    ["expected", "epv", "reverse", "def10"], [15.58791, 14.60333, 14.39387, 14.44372]
):
    test(
        k,
        np.mean(np.diff((g[k] - g.pts).values.reshape(-1, 2)) ** 2) ** 0.5,
        a,
        len(g) // 2,
    )
r = read("rotations").query("arm=='strict'")
for h, p, a in [
    (r, "route", 7.73598),
    (r, "balanced", 7.77714),
    (r[r.new == 1], "route", 7.75065),
    (r[r.new == 1], "direct", 7.71382),
]:
    test(p, ((h.actual - h[p]) ** 2).mean() ** 0.5, a, len(h))
g = read("economic").query("panel=='strict'")
for k, a in [("platt", 0.1730168), ("phase_logit", 0.1730018)]:
    test(k, ((g[k] - g.label) ** 2).mean(), a, len(g))
assert (
    g.flag.sum() == g.pick_phase_logit.sum() == 123
    and (g.flag & g.pick_phase_logit).sum() == 64
)
for sel, mean, gap in [
    (g.flag, -0.39986, 1.36045),
    (g.pick_phase_logit, -0.53662, 0.62167),
]:
    test("realized", g.actual[sel].mean(), mean, sel.sum())
    test("optimism", (g.mu - g.actual)[sel].mean(), gap, sel.sum())
for k, a in [("previous", 0.14758), ("score", 0.13784)]:
    test(k, pd.read_csv(P / "hazard.csv").query("arm=='strict'")[k].mean(), a, 9)
for f, p, a in [
    (read, "mean", 6.22093),
    (prior, "forecast", 6.24313),
    (read, "forecast", 6.24246),
]:
    h = f("insertion").query("panel=='strict'")
    test(p, ((h.actual - h[p]) ** 2).mean() ** 0.5, a, len(h))
pd.DataFrame(rows, columns=["name", "value", "parent", "n"]).to_csv(
    out / "audit.csv", index=False
)
db = duckdb.connect(str(ROOT / "var/databall.duckdb"), read_only=True)
for k in ["inventory", "catalog", "regular", "seasons", "accounting"]:
    pd.read_csv(P / (k + ".csv")).to_csv(out / (k + ".csv"), index=False)
db.sql(
    """select end_year season, count(*) entries,count(distinct team_id) teams,count(distinct coach) coaches from coaches group by all order by 1"""
).df().to_csv(out / "staff.csv", index=False)
print(len(rows), "checks passed")
