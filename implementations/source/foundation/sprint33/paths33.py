"""Visual-only candidate construction. N,T,J,xy where J is original roster slot."""

from compare32 import *
from paths import cap

S = Path(os.environ["D32"])
ticks = grid / 2


def link(x, w):
    # Highest utility chain, omitting isolated observations. Across lengthy
    # interruptions retain a weakly penalized restart rather than force motion.
    n, t, j = w.shape
    v = x.transpose(0, 2, 1, 3).reshape(n * j, t, 2).astype("f")
    conf = w.transpose(0, 2, 1).reshape(n * j, t).astype("f")
    valid = conf > 0
    val = np.full_like(conf, -1e5)
    prev = np.full(conf.shape, -1, "i")
    idx = np.arange(n * j)
    xy = np.nan_to_num(v)
    for k in range(t):
        if k:
            # consider last 40 frames plus best remote prefix
            lo = max(0, k - 40)
            dt = np.arange(k - lo, 0, -1, dtype="f")
            delta = xy[:, k, None, :] - xy[:, lo:k]
            length = np.sqrt(delta[:, :, 0] ** 2 + delta[:, :, 1] ** 2)
            cost = (
                np.minimum(
                    5.5,
                    (np.maximum(0, length - 0.68 * dt - 0.6) / (0.42 + 0.065 * dt))
                    ** 2,
                )
                + 0.025 * dt
            )
            q = val[:, lo:k] - cost
            i = q.argmax(1)
            best = q[idx, i]
            i += lo
            if lo:
                remote = val[:, :lo].argmax(1)
                r = val[idx, remote] - 4.5
                i = np.where(r > best, remote, i)
                best = np.maximum(best, r)
            prev[:, k] = np.where(best > 0, i, -1)
        else:
            best = 0
        val[:, k] = np.where(
            valid[:, k], np.maximum(best, 0) + conf[:, k] ** 2 - 0.22, -1e5
        )
    path = np.zeros_like(valid)
    k = val.argmax(1)
    for _ in range(t):
        active = k >= 0
        if not active.any():
            break
        path[idx[active], k[active]] = True
        k = np.where(active, prev[idx, k], -1)
    ok = path.reshape(n, j, t).transpose(0, 2, 1) & (w > 0)
    return np.where(ok[..., None], x, np.nan), w * ok


def fields(root, i):
    z = np.load(root / f"out{i}.npz")
    raw = np.stack([np.load(root / f"p{j}.npz")["a"] for j in range(i, i + 30)])
    a = old.observations(raw, None, z["camF"], True)
    post = z["post"]
    p = 0.87 * z["digit"][..., :5] + 0.13 * np.nan_to_num(a[..., 3:8])
    score = 0.26 * p + 0.74 * post
    x, w = choose(a, score, 0.58)
    anchors, mass = link(x, w)
    bank = z["bank"]
    return bank, anchors, mass, z["BCDEF"], x, w


def bridges(x, w, quick):
    idx = np.arange(201)[None, :, None]
    ok = w > 0
    past = np.maximum.accumulate(np.where(ok, idx, -1), axis=1)
    future = np.minimum.accumulate(np.where(ok, idx, 201)[:, ::-1], axis=1)[:, ::-1]

    def grab(z, i):
        return np.take_along_axis(z, i.clip(0, 200), 1)

    def loc(i):
        return np.nan_to_num(grab(x, i[..., None]))

    l = past[:, grid // 2]
    r = future[:, grid // 2 + 1]
    left = l >= 0
    right = r < 201
    ta = ticks[None, :, None]
    a = loc(l)
    b = loc(r)
    # Robust 6-frame velocities from independent sides of a gap
    pl = grab(past, l - 6)
    pr = grab(future, r + 6)
    vl = cap((a - loc(pl)) / (l - pl).clip(1)[..., None], 0.68) * (pl >= 0)[..., None]
    vr = cap((loc(pr) - b) / (pr - r).clip(1)[..., None], 0.68) * (pr < 201)[..., None]
    u = ((ta - l) / (r - l)).clip(0, 1)[..., None]
    line = a + (b - a) * u
    chord = (b - a) / (r - l)[..., None]
    dl = (vl - chord) * (pl >= 0)[..., None]
    dr = (vr - chord) * (pr < 201)[..., None]
    bend = (r - l)[..., None].clip(0, 33) * u * (1 - u) * ((1 - u) * dl - u * dr)
    line = np.where(
        left[..., None],
        np.where(right[..., None], line, a),
        np.where(right[..., None], b, quick),
    )
    edge = np.where(
        left[..., None],
        vl * (ta - l)[..., None].clip(0, 10),
        -vr * (r - ta)[..., None].clip(0, 10),
    )
    both = left & right
    hermite = line + np.where(both[..., None], bend, edge)
    # infer relational displacement at unreliable ticks from the closest
    # opponent at the closest bracket, plus mean teammate movement
    pos = np.arange(40)[None, :, None]
    anchor = np.where(left & (~right | ((ta - l) < (r - ta))), l, r)
    ref = np.rint((anchor - 1.5) / 5).astype(int).clip(0, 39)
    near = np.take_along_axis(hermite, ref[..., None], 1)
    opp = slots[:, None] // 5 != slots[None, :] // 5
    nb = hermite[np.arange(len(x))[:, None, None], ref]
    dist = norm(nb - near[..., None, :])
    wt = np.where(opp, np.exp(-dist / 3), 0.035)
    wt = np.where(dist < 0.01, 0, wt)
    motion = ((hermite[:, :, None] - nb) * wt[..., None]).sum(3) / (
        wt.sum(3)[..., None] + 0.05
    )
    relation = line + 0.5 * cap(near + motion - line, 4)
    # diffuse velocity when a name is unsupported
    gap = np.where(both, r - l, np.where(left, ta - l, np.where(right, r - ta, 201)))
    strength = np.minimum((ta - l) + 201 * ~left, (r - ta) + 201 * ~right)
    modes = np.stack([line, hermite, relation]).clip([47, 0], [94, 50]).astype("f")
    return modes, gap, strength, ~both


def prep(i, root=S):
    bank, x, w, control, allx, allw = fields(root, i)
    modes, gap, near, edge = bridges(x, w, bank[1])
    out = R / ("dev" if root == S else "test")
    np.savez(
        str(out) + str(i),
        bank=bank,
        anchors=x,
        mass=w,
        control=control,
        modes=modes,
        gap=gap,
        near=near,
        edge=edge,
        raw=allx,
        confidence=allw,
    )
    print(i, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        with Pool(2) as pool:
            pool.map(prep, range(0, 1200, 30), chunksize=1)
    else:
        prep(0)
