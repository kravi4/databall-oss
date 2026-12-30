from recover24 import *
from metrics24 import rows
import os, json
from pathlib import Path

q = Path(os.environ["Q"])
v = np.load(q / "rows.npz")
z = np.load(q / "K.npz")
k = [
    v["s23"][:, 2].mean(),
    v["full"][:, 1].mean(),
    v["full"][:, 2].mean(),
    int(v["full"][z["call"] == 3, 2].sum()),
]
assert np.allclose(k, [0.4917, 0.8061, 0.2425, 0], atol=0.000051)
x = np.random.default_rng(17).normal(size=(10, 80, 2, 2))
init = x[:, 0]
for m in range(1, 17):
    times = uniform(10, m)
    f = x[np.arange(10)[:, None], times - 1]
    for lag in [0, 5, 80]:
        p = bridge(init, times, f, lag)
        new = f.copy()
        new[times > 40] += 10
        assert np.allclose(p[np.arange(10)[:, None], times - 1], f)
        if lag < 80:
            assert np.array_equal(
                bridge(init, times, new, lag)[:, : 40 - lag], p[:, : 40 - lag]
            )
        reveal = ticks % 5 == 0
        truth = x.copy()
        truth[:, reveal] += 20
        assert np.array_equal(
            rows(p, truth, ~reveal[None].repeat(10, 0)),
            rows(p, x, ~reveal[None].repeat(10, 0)),
        )
Path("evidence/replay.json").write_text(json.dumps(dict(K=k, lag=[0, 5], budgets=16)))
