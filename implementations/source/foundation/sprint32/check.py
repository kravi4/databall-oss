from compare32 import *


def check():
    s = 150
    n = 4
    a = np.stack([np.load(R31 / f"p{i}.npz")["a"] for i in range(s, s + n)])
    h = np.load(R31 / "out150.npz")["camCD"][:n]
    v = old.observations(a, None, h, True)
    ball = geo.project(h, a[:, :, :1, 14:16])[:, grid // 2, 0]
    d = classify(
        np.stack([np.load(R / f"dev{i}.npy") for i in range(s, s + n)]), load()
    )
    paths, mid = experts(v, d, ball, True)
    ix = np.random.default_rng(91).permutation(14)
    comp, _ = experts(v[:, :, ix], d[:, :, ix], ball, True)
    print("box order drift", np.max(abs(np.stack(paths) - comp)), flush=True)
    np.testing.assert_allclose(paths, comp, atol=0.001, rtol=0)
    perm = np.array([2, 0, 4, 3, 1])
    full = np.r_[perm, perm + 5]
    q = d.copy()
    q[..., :5] = d[..., perm]
    props = [choose(v, mid, lo) for lo in [0.48, 0.62, 0.88]]
    x, w = global_path(props)
    r, _ = global_path([choose(v, mid[..., perm], lo) for lo in [0.48, 0.62, 0.88]])
    np.testing.assert_allclose(x[:, :, full], r, atol=0.001, equal_nan=True)
    for j in range(10):
        for l in range(j):
            assert not (x[:, :, j] == x[:, :, l]).all(-1).any()
    b = v.copy()
    b[:, 70:110] = np.nan
    t, _ = experts(b, q, ball, True)
    assert np.isfinite(t).all()
    print("equivariance, uniqueness, extended gaps passed", flush=True)
    if Path("evidence/gate.npz").exists():
        gate = stack_weights("gate")
        o, t = predict(a, d, {"R": h, "F": h}, gate)
        assert np.array_equal(o["BCDE"], o["BCDEF"])
        gt = np.load(R31 / "panel.npz")["CDF"][s : s + n]
        np.testing.assert_allclose(
            pair(o["R"], np.load(R31 / "groups.npz")["ids"][s : s + n]), gt, atol=0.0001
        )
        print("matched camera, frozen predictions, full sweep pass")


if __name__ == "__main__":
    check()
