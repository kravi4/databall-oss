from route import *
import hashlib

for lock in ["freeze", "lock", "extra.freeze"]:
    for line in Path("evidence", lock).read_text().splitlines():
        digest, p = line.split("  ")
        if Path(p).is_absolute():
            p = T / Path(p).name
        if not Path(p).is_absolute() and (Path("locked") / p).is_file():
            p = Path("locked") / p
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest, p
report = {}
for name, level in tests + [("follow", 0)]:
    tag = name + str(level) if name != "follow" else name
    x, j, h = read14(name)
    z = np.load(T / f"pred{tag}.npz")
    a = np.load(T / f"stats{tag}.npz")
    scores = json.load(open(f"evidence/{tag}.json"))
    for k in a.files:
        check = score(t.tensor(z[k]), x, j)
        assert np.allclose(check, a[k]) and np.allclose(agg(check[None]), scores[k]), k
    key = "candidate" if name == "follow" else groups
    raw = a[key]
    n = len(x)
    rng = np.random.default_rng(617)
    runs = []
    for _ in range(100):
        idx = rng.integers(0, n, size=(100, n))
        runs.append(np.stack([np.sqrt(raw[idx, 0].mean(1)), raw[idx, 4].mean(1)], 1))
    report[tag] = [
        len(a.files),
        int(raw[:, 4].sum()),
        np.quantile(np.concatenate(runs), [0.025, 0.975], axis=0).tolist(),
    ]
for name in ["transfer", "original"]:
    x, j, h = read14(name)
    a = np.load(T / f"joint{name}.npz")
    scores = json.load(open(f"evidence/joint{name}.json"))
    for key in a.files:
        k = int(key[-1])
        ids = j[:120, None] // 5 * 5 + (j[:120, None] + t.arange(k)) % 5
        d = (
            x[:120].gather(2, ids[:, None, :, None].expand(-1, 40, -1, 2))
            - t.tensor(a[key])
        ).norm(dim=-1)
        if not key.startswith("full"):
            d = d[:, 8:32]
        assert abs(float(d.square().mean().sqrt()) - scores[key][0][0]) < 1e-4
        assert (
            abs(float((d.amax((1, 2)) <= 5).float().mean()) - scores[key][0][4]) < 1e-6
        )
print(report)
dump("verify", report)
