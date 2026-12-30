from veteran.skills_v7.base import V1, V2, V3, V4, V5, V6, B as V7
from veteran.skills_v9.base import V8
from veteran.skills_v11.base import V9, V10, B, ROOT, digest, read, pd, json
from veteran.validation.run import check
import numpy as np

D = ROOT / "var/skills_v12/bench"
assert not (D / "release.json").exists()
for i, p in enumerate([V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, B], 1):
    print(i, len(check(p)["hashes"]), flush=True)
m = json.loads((ROOT / "papers/manifest.json").read_text())
for k, h in m.items():
    assert digest(ROOT / "papers" / k) == h, k
(D / "parentpapers.json").write_text(json.dumps(m))
rows = []


def test(k, v, b, t=1e-5):
    rows.append([k, v, b, t, abs(v - b) <= t])
    pd.DataFrame(
        rows, columns=["item", "measured", "expected", "tolerance", "match"]
    ).to_csv(D / "reconcile.csv", index=False)


def csv(k):
    return pd.read_csv(B / (k + ".csv"))


for k, n in zip(
    ["audit", "comparisons", "folds", "cohorts", "metric_tests"],
    [204, 1769, 15921, 3568, 432],
):
    test(k, len(csv(k)), n)
test("panels", len(list((B / "cases").glob("*.parquet"))), 79)
test("artifacts", len(check(B)["hashes"]), 312)
for a, n, p in [("full", 14439, 2864246), ("strict", 11900, 2358126)]:
    r = csv("regular").query("arm==@a")
    test(a, r.games.sum(), n)
    test(a + "pos", r.possessions.sum(), p)
for (t, a), r in csv("primary").groupby(["target", "panel"]):
    f = read("cases/" + t + "__" + a)
    for v in r.itertuples():
        for k, b in [(v.reference, v.base), ("v11_joint", v.score)]:
            test(
                t + v.scope + k,
                np.average(
                    (f.actual - f[k]) ** 2,
                    weights=None if v.weight == "case" else f[v.weight],
                )
                ** 0.5,
                b,
            )


def rm(g, y, k):
    return np.mean((g[y] - g[k]) ** 2) ** 0.5


g = read("margins").query("arm=='strict'")
for k, b in [("reverse", 14.393874), ("model", 14.372688)]:
    test(k, rm(g, "pts", k), b)
g = read("rotations").query("arm=='strict' and new==1")
test("direct", rm(g, "actual", "direct"), 7.713819)
test(
    "received",
    rm(read("simulated").query("arm=='strict' and new==1"), "actual", "model"),
    7.745527,
)
g = read("economic").query("panel=='strict'")
for k, b in [("flag", -0.399857), ("sel_rank11", -0.359947)]:
    test(k, g.actual[g[k]].mean(), b)
for p, k, b in [
    (B, "mean", 6.22093),
    (B, "forecast", 6.24571),
    (V10, "forecast", 6.24246),
]:
    test(
        str(p.name) + k,
        rm(
            pd.read_parquet(p / "insertion.parquet").query("panel=='strict'"),
            "actual",
            k,
        ),
        b,
    )
for v, n, b in zip(csv("geometry").itertuples(), [22277, 29097], [3.50524, 5.58893]):
    test(str(v.season), v.n, n)
    test("gap" + str(v.season), v.gap, b)
test("links", len(read("coords")), 51374)
g = read("spatial_cases").query("arm=='strict'")
for k, b in zip(
    ["locationP", "uniformP", "nearestP", "stickyP"],
    [0.23520, 0.23410, 0.23707, 0.23709],
):
    test(k, rm(g, "target", k) ** 2, b)
print(rows[-13:])
assert all(r[-1] for r in rows)
for name, mask, models in [
    ("within", "arm=='strict'", dict(location=0.22321, nearest=0.22177)),
    (
        "activity",
        "arm=='strict' and mask=='known'",
        dict(v10=0.11336, active11=0.10665, all=0.09983),
    ),
]:
    for k, b in models.items():
        x = csv(name).query(mask + " and model==@k")
        test(name + k, np.average(x.brier, weights=x.n), b)
assert all(r[-1] for r in rows)
