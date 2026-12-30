from recover33 import *


def development():
    # Retrospective S only. Keep fit, margin selection and diagnostic rows apart.
    y = np.load(S / "S.npy", mmap_mode="r")
    ids = np.load(S / "groups.npz")["ids"]
    rows = []
    for i in range(0, 1200, 30):
        z = dict(np.load(R / f"dev{i}.npz"))
        res = predict33(z)

        def win(v):
            err = norm(
                pair(v, ids[i : i + 30])
                - pair(y[i : i + 30, grid + 50, :10], ids[i : i + 30])
            )
            return (err <= 5).all((1, 2))

        control = win(z["control"])
        bank = np.stack([win(v) for v in z["bank"]]).any(0)
        rows.append(
            np.stack(
                [
                    control,
                    bank,
                    *[win(res[k]) for k in ("Direct", "Rank", "Selective", "Full")],
                ],
                1,
            )
        )
    a = np.concatenate(rows)
    missed = a[:, 1] & ~a[:, 0]
    assert missed.sum() == 199
    stats = {}
    for label, sl in [
        ("fit", slice(900)),
        ("tune", slice(900, 1050)),
        ("diagnostic", slice(1050, 1200)),
        ("all", slice(None)),
    ]:
        b = a[sl]
        stats[label] = dict(
            n=len(b),
            count=b.sum(0),
            missed=missed[sl].sum(),
            rescued=b[missed[sl]].sum(0),
            damage=(b[:, 0, None] & ~b).sum(0),
        )
    write("exposed", stats)
    print(stats, flush=True)


def checks():
    z = dict(np.load(R / "dev0.npz"))
    f = predict33(z)
    # Identity-preserving roster relabeling applied consistently to decoded tracks.
    j = np.r_[3, 2, 4, 1, 0, 6, 9, 8, 7, 5]
    zp = {
        k: np.take(v, j, axis=3 if k in ("bank", "modes") else 2) for k, v in z.items()
    }
    np.testing.assert_allclose(predict33(zp)["Full"], f["Full"][:, :, j], atol=0.0001)
    # No labels, targets, IDs or visibility inputs in the inference interface.
    assert set(z) == set(
        "bank anchors mass control modes gap near edge raw confidence".split()
    )
    assert np.array_equal(
        predict33(dict(z, control=z["control"] * 0))["Full"], f["Full"]
    )
    # Forward control must not move when later observations and geometry change.
    raw = np.stack([np.load(S / f"p{i}.npz")["a"] for i in range(4)])
    d = np.load(S / "out0.npz")["digit"][:4]
    h = np.stack([np.load(S / f"geo{i}.npz")["h"] for i in range(4)])
    q = causal(raw, d, h)
    raw[:, 100:] = np.nan
    d[:, 100:] = 0
    h[:, 100:] = 0
    assert np.array_equal(q[:, :20], causal(raw, d, h)[:, :20])
    # controlled simultaneous gaps in constant velocity chains
    t = np.arange(201)[None, :, None, None]
    x = np.broadcast_to([60, 10] + t * [0.1, 0.05], (2, 201, 10, 2)).copy()
    m = np.ones(x.shape[:-1])
    m[:, 60:100, :2] = 0
    m[:, :12, 2] = 0
    m[:, 180:, 3] = 0
    x[m == 0] = np.nan
    a, w = link(x, m)
    modes, g, n, e = bridges(a, w, z["bank"][1, :2])
    assert (
        np.isfinite(modes).all()
        and g.max() >= 40
        and e[:, 0, 2].all()
        and e[:, -1, 3].all()
    )
    assert (
        np.max(abs(modes[1, 0, :, 0] - ([60, 10] + ticks[:, None] * [0.1, 0.05])))
        < 0.001
    )
    print(
        "Causal prefix, roster permutation, control perturbation, multiple gaps and endpoints passed",
        flush=True,
    )


if __name__ == "__main__":
    checks()
    development()
