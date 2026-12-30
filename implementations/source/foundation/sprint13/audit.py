from evaluate import *
import hashlib

out = {}
for i in [3, 4]:
    a = json.load(open(f"evidence/panel{i}.json"))
    x, j, h = panel(i)
    b = np.load(R / f"metrics{i}.npz")
    for k in b.files:
        assert np.allclose(agg(b[k]), a[k])
    bygroup = {}
    for ns, s in enumerate(seeds):
        pred = np.load(R / f"pred{i}-{s}.npz")
        for k in b.files:
            assert np.allclose(score(t.tensor(pred[k]), x, j), b[k][ns])
        for g, mask in [
            ("attack", j < 5),
            ("defense", j >= 5),
            ("switch", h[:, :, 2].bool().any(1)),
            ("trap", h[:, :, 1].bool().any(1)),
            ("error", h[:, :, 5].bool().any(1)),
        ]:
            if mask.any():
                bygroup[g] = [
                    int(mask.sum()),
                    agg(b[six][:, mask]),
                    agg(b["temporal"][:, mask]),
                ]
    assert len(b.files) == 27, len(b.files)
    out[str(i)] = dict(
        groups=bygroup,
        prob=np.mean(a["prob"], 0).tolist(),
        tactics=np.mean(a["tactics"], 0).tolist(),
        any=int(b[six][:, :, 4].any(0).sum()),
        all=int(b[six][:, :, 4].all(0).sum()),
    )
    print(i, len(b.files), out[str(i)]["any"], out[str(i)]["all"])
for path in ("freeze", "lock.sha256", "post.sha256"):
    for line in Path("evidence", path).read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
dump("audit", out)
