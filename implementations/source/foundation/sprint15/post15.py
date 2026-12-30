# Exploratory intervals on precomputed rows, no further inference
import numpy as np, json, os
from pathlib import Path

d = np.load(Path(os.environ["U"]) / "Crows.npz")
result = {}
for k in ["A", "physical", "signature", "ABCDE"]:
    g = np.random.default_rng(411)
    out = []
    for _ in range(100):
        j = g.integers(1200, size=(100, 1200))

        def metric(name):
            x = d[name][j].mean(1)
            return np.stack([x[:, 0] ** 0.5, x[:, 4]], 1)

        s = metric(k)
        out.append(np.c_[s, s - metric("ABCDEF")])
    result[k] = np.quantile(np.concatenate(out), [0.025, 0.975], axis=0).tolist()
Path("evidence/exploratory.json").write_text(json.dumps(result, indent=2))
print(result)
