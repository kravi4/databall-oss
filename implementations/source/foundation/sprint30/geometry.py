from stimulus import *


def borders(l):
    # sample four long line segments in image space
    col = np.arange(85, 400, 6)
    row = np.arange(80, 190, 3)
    a = l[10:101, col]
    b = l[158:248, col]
    c = l[row, :120]
    d = l[row, 360:]

    def edge(v, axis, base, flip):
        f = np.flip(v, axis) if flip else v
        q = f.argmax(axis)
        return np.where(
            f.max(axis) > 0,
            base + (v.shape[axis] - 1 - q - 1 if flip else q + 1),
            np.nan,
        )

    top = edge(a, 0, 10, False)
    bottom = edge(b, 0, 158, True)
    left = edge(c, 1, 0, False)
    right = edge(d, 1, 360, True)
    return np.c_[np.r_[col, col, left, right], np.r_[top, bottom, row, row]]


def solve(z):
    n = len(z)
    ok = np.isfinite(z).all(2)
    x, y = ((np.nan_to_num(z) - [240, 144]) / 240).transpose(2, 0, 1)
    r = x * x + y * y
    m = np.arange(z.shape[1])
    X = m >= 106
    ref = np.where((m < 53) | ((m >= 106) & (m < 143)), -1.0, 1.0)
    # normalized court coordinates, shared lens and perspective
    p = np.tile([1.14, 0, 0, 0, 2.61, 0.08, 0, 0, -0.01], (n, 1))
    reg = np.array([0.3, 0.24, 0.14, 0.18, 0.18, 0.15, 0.65, 0.55, 1.5])
    reg *= 0.07
    for width in [
        0.43,
        0.31,
        0.24,
        0.19,
        0.15,
        0.12,
        0.1,
        0.08,
        0.06,
        0.05,
        0.04,
        0.03,
        0.03,
    ]:
        u = 1 + p[:, 8:9] * r
        L = np.stack(
            [
                X * x,
                X * y,
                X * u,
                (~X) * x,
                (~X) * y,
                (~X) * u,
                -ref * x,
                -ref * y,
                -ref * r,
            ],
            2,
        )
        # fixed point radial numerator term from the previous step
        res = (L @ p[..., None])[..., 0] - ref
        w = ok / (1 + (res / width) ** 2) ** 2
        W = L.transpose(0, 2, 1) * w[:, None, :]
        p = np.linalg.solve(
            W @ L + np.diag(reg),
            (W @ ref + reg * [1.14, 0, 0, 0, 2.61, 0.08, 0, 0, -0.01])[..., None],
        )[..., 0]
        p[:, 8] = p[:, 8].clip(-0.095, 0.075)
    return np.c_[p, w.sum(1)]


def project(p, pts):
    x, y = ((pts - [240, 144]) / 240).transpose(3, 0, 1, 2)
    a, b, c, d, e, f, g, h, k = p[..., None].transpose(2, 0, 1, 3)[:9]
    u = 1 + k * (x * x + y * y)
    return np.stack([a * x + b * y + c * u, d * x + e * y + f * u], -1) / (
        u + g * x + h * y
    ).clip(0.5)[..., None] * [23.5, 25] + [70.5, 25]


def proc(i):
    import time

    while not (R / f"t{i}.npz").exists():
        time.sleep(2)
    rows = []
    with open(R / f"f{i}", "rb") as fp:
        for _ in times:
            im = cv.imdecode(
                np.frombuffer(fp.read(int.from_bytes(fp.read(4), "little")), np.uint8),
                1,
            )
            floor = np.partition(im[74:192:6, ::8, 0].flatten(), 945)[945]
            l = cv.inRange(im, (int(floor) + 30, 165, 175), (255, 255, 255))
            rows.append(borders(l))
    np.save(R / f"h{i}", solve(np.stack(rows)))


if __name__ == "__main__":
    with Pool(3) as pool:
        pool.map(proc, range(1200), chunksize=1)
