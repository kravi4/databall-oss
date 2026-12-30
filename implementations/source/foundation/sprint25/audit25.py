from model25 import *

a = np.load(D / "observations.npz")
v = np.load(D / "rows.npz")["full"]
g = a["gaps"].max(1)
bins = []
for lo, hi in [(0, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 8)]:
    q = (g > lo) & (g <= hi)
    bins.append([lo, hi, int(q.sum()), int(v[q, 2].sum())])
assert sum(t[2] for t in bins) == 1200
# Re-time the decoder from frozen observations alone. Reconstruct confidence from R.
b = np.load(D / "M.npz")["initial"][:, :10]
x = a["xy"]
c = np.where(a["visible"], 1 - np.sqrt((a["variance"] - 0.05) / 2), 0)
start = time.process_time()
y = recover(b, x, c, 80, True)
duration = time.process_time() - start
assert np.isfinite(y).all()
out = json.loads(Path("evidence/results.json").read_text())
cpu = out["arms"]["full"]["cpu"] + duration
audit = dict(
    gaps=bins,
    decode=duration,
    totalEstimate=cpu,
    wholePerCPU=v[:, 2].sum() / cpu,
    whole=int(v[:, 2].sum()),
    points=int(v[:, 0].sum()),
    wholePerFrame=v[:, 2].mean() / 18,
)
print(audit)
Path("evidence/audit.json").write_text(json.dumps(audit))
truth = np.load(D / "M.npz")["x"][:, 4::5, :10]
dist = norm(x[:, :, :, None] - truth[:, :, None])
ok = (dist.argmin(-1) == np.arange(10)) & (dist.min(-1) < 2)
mask = a["visible"]
brier = np.mean((c[mask] - ok[mask]) ** 2)
idx = np.arange(len(x))
cut = 5 + idx % 6
both = mask[idx, cut] & mask[idx, cut - 1]
stable = (ok[idx, cut] & ok[idx, cut - 1])[both].mean()
from bench25 import stats

rot = np.load(D / "M.npz")["call"] == 3
rng = np.random.default_rng(41)
ci = np.percentile(
    [stats(v[h], rot[h]) for h in rng.integers(1200, size=(5000, 1200))],
    [2.5, 97.5],
    axis=0,
)
result = dict(
    brier=brier,
    confidence=c[mask].mean(),
    across=stable,
    both=int(both.sum()),
    ci=ci.tolist(),
    rotHits=int(v[rot, 2].sum()),
)
print(result)
Path("evidence/calibration.json").write_text(json.dumps(result))
