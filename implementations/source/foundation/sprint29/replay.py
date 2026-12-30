from panel import *

S = Path(os.environ["D28"])


def historical():
    original = np.load(D / "O.npy", mmap_mode="r")[:, 50:]
    ids = np.load(D / "groups.npz")["ids"]
    target = np.take_along_axis(original[:, grid], ids[:, None, :, None], 2)
    parts = [S / f"part{i}.npz" for i in range(0, 1200, 100)]
    assert all(
        sha(p) == l.split()[0]
        for p, l in zip(
            parts,
            Path("../sprint28/evidence/predictions.sha256").read_text().splitlines(),
        )
    )
    rows = {}
    for name, y in [
        ("integrated", np.load(D / "rate25.npy")),
        ("hybrid", np.load(D / "frontOnly.npy")),
        ("BC", np.concatenate([np.load(f)["p"][6, 0] for f in parts])),
        ("ABCDEFG", np.load(S / "complete.npy")),
    ]:
        e = np.linalg.norm(y - target, axis=-1)
        rows[name] = [
            int((e <= 5).all((1, 2)).sum()),
            float((e <= 5).mean()),
            float(np.sqrt((e**2).mean())),
        ]
    assert [v[0] for v in rows.values()] == [674, 748, 1121, 1181]
    diagnosis = []
    for i in np.where(e.max((1, 2)) > 5)[0]:
        j, l = np.argwhere(e[i] > 5)[0]
        a = np.load(S / f"g{i}.npz")["state"][:, ids[i, l]]
        t = grid[j] // 2
        assert a[t] != 2
        seen = np.where(a == 2)[0]
        diagnosis.append(
            [
                int(i),
                int(j),
                int(a[t]),
                (
                    "initial"
                    if seen.min() > t
                    else "terminal" if seen.max() < t else "internal"
                ),
                float(e[i, j, l]),
            ]
        )
    assert len(diagnosis) == 19
    (R / "diagnosis.json").write_text(json.dumps(diagnosis))
    rows["types"] = {
        k: sum(v[3] == k for v in diagnosis)
        for k in ("initial", "terminal", "internal")
    }
    print(rows)
    Path("evidence/history.json").write_text(json.dumps(rows))


def fit():
    # development roster calibration for probability of a correct read
    p = []
    for i in range(150):
        a = np.load(D / f"p{i}.npz")["a"][
            np.isin(np.unique(np.r_[0:401:2, -50:0:10, 0:401:5]), times)
        ]
        ids = np.load(S / f"g{i}.npz")["ids"][0]
        ok = np.isfinite(a[..., 0])
        q = a[ok]
        good = q[:, 0] * 5 + q[:, 3:8].argmax(1) == ids[ok]
        p.append(np.c_[q[:, 3:8].max(1), q[:, 13], good])
    a = np.concatenate(p)
    k = (a[:, 0] * 10).astype(int).clip(0, 9) * 5 + (a[:, 1] * 5).astype(int).clip(0, 4)
    rate = (np.bincount(k, a[:, 2], minlength=50) + 1) / (
        np.bincount(k, minlength=50) + 2
    )
    Path("evidence/confidence.json").write_text(json.dumps(rate.tolist()))


if __name__ == "__main__":
    historical()
    fit()
