from veteran.skills_v7.base import V1, V2, V3, V4, V5, V6, B as V7
from veteran.skills_v9.base import V8
from veteran.skills_v11.base import V9, V10, B as V11
from veteran.skills_v12.base import B, ROOT, digest, read, pd, json
from veteran.validation.run import check
import numpy as np

from .base import B as D

assert not (D / "release.json").exists()
for i, p in enumerate([V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, B], 1):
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
    ["reconcile", "comparisons", "folds", "cohorts", "metric_tests"],
    [232, 1914, 17226, 3796, 360],
):
    test(k, len(csv(k)), n)
test("panels", len(list((B / "cases").glob("*.parquet"))), 79)
test("artifacts", len(check(B)["hashes"]), 422)
for a, n, p in [("full", 14439, 2864246), ("strict", 11900, 2358126)]:
    r = csv("regular").query("arm==@a")
    test(a, r.games.sum(), n)
    test(a + "pos", r.possessions.sum(), p)
for (t, a), r in csv("primary").groupby(["target", "panel"]):
    f = read("cases/" + t + "__" + a)
    for v in r.itertuples():
        for k, b in [(v.reference, v.base), ("v12_joint", v.score)]:
            test(
                t + v.scope + k,
                np.average(
                    (f.actual - f[k]) ** 2,
                    weights=None if v.weight == "case" else f[v.weight],
                )
                ** 0.5,
                b,
            )


assert all(r[-1] for r in rows)
