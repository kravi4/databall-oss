from pathlib import Path
import json, hashlib
from collections import Counter
import numpy as np
from arena import R, times, grid

# Freeze integrity and independent metric sanity checks.
assert len(times) == 201 and len(grid) == 40 and not set(times) & set(grid)
for name, h in json.load(open("evidence/seal.json")).items():
    path = R / name if name.endswith(("npy", "npz")) else Path(name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == h
t = np.load(R / "R.npy", mmap_mode="r")
n = np.load(R / "groups.npz")
assert t.shape == (1200, 451, 11, 2) and len(np.unique(n["roster"])) == 12000
assert (n["ids"][:, 0] != n["ids"][:, 1]).all()
assert (n["ids"][:, 0] // 5 == n["ids"][:, 1] // 5).all()
from metrics import failure, estimate

d = np.zeros((1200, 201), bool)
d[:600, 10:14] = True
assert np.all(failure(d)[:600] == 4) and not failure(d)[600:].any()
e = np.full((1200, 40, 2), 5.0)
e[-120:, 0, 1] = 25.0
v, _ = estimate(e, d, np.arange(1200)[None])
assert v[0] == 90 and v[2] == 25 and np.isclose(v[1], 200 / 201)
print(
    "Inclusive cutoff, tail, drift runs, denominator, seed and roster checks pass",
    Counter(n["call"].tolist()),
)
