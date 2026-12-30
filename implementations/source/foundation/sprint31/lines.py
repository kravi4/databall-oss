from arena import *

sys.path.insert(0, "../sprint30")
import geometry as geo
import time

col = np.arange(85, 400, 6)
row = np.arange(80, 190, 3)


def strips(im):
    g = im[:, :, 0]
    return np.vstack(
        [g[:120, col].T, g[249:129:-1, col].T, g[row, :120], g[row, 479:359:-1]]
    ).copy()


def train():
    rng = np.random.default_rng(401)
    # learn boundary response from independently lit and compressed court profiles
    n = 16000
    x = np.arange(-18, 19)
    loc = rng.uniform(-9, 9, (n, 1))
    u = x - loc
    bg = rng.uniform(18, 66, (n, 1))
    floor = rng.uniform(116, 165, (n, 1))
    y = np.where(
        abs(u) < rng.uniform(1.2, 2.2, (n, 1)), 245, np.where(u < 0, bg, floor)
    )
    y = cv.GaussianBlur(y.astype("f"), (3, 1), 0.7) * rng.uniform(
        0.78, 1.05, (n, 1)
    ) + rng.normal(0, 9, (n, len(x)))
    a = np.lib.stride_tricks.sliding_window_view(y, 11, axis=1).reshape(-1, 11) / 255.0
    b = np.exp(-0.5 * (u[:, 5:-5] / 1.45) ** 2).ravel()
    a = np.c_[a, np.ones(len(a))]
    w = np.linalg.solve(a.T @ a + np.eye(12) * 0.05, a.T @ b)
    return w.astype("f")


def points(im, w):
    a = strips(im)
    z = cv.filter2D(
        a,
        cv.CV_32F,
        w[None, :11] / 255,
        delta=float(w[-1]),
        borderType=cv.BORDER_REPLICATE,
    )
    z[:, :4] = -1
    z[:, 116:] = -1
    k = z.argmax(1)
    q = z[np.arange(180), k]
    k = np.where(q > 0.29, k, np.nan)
    top, bottom, left, right = np.split(k, [53, 106, 143])
    return np.c_[
        np.r_[col, col, left, 479 - right], np.r_[top, 249 - bottom, row, row]
    ], np.clip((q - 0.24) * 2, 0, 1)


def process(i):
    while not (R / f"t{i}.npz").exists():
        time.sleep(1)
    m = []
    a = []
    w = np.load("evidence/line.npy")
    with (R / f"f{i}").open("rb") as f:
        for _ in times:
            im = cv.imdecode(
                np.frombuffer(f.read(int.from_bytes(f.read(4), "little")), np.uint8), 1
            )
            floor = np.partition(im[74:192:6, ::8, 0].flatten(), 945)[945]
            m.append(
                geo.borders(
                    cv.inRange(im, (int(floor) + 30, 165, 175), (255, 255, 255))
                )
            )
            a.append(points(im, w))
    p, weights = map(np.stack, zip(*a))
    m = np.stack(m)
    np.savez(R / f"lines{i}", raw=m, learn=p, w=weights, h=geo.solve(m), d=geo.solve(p))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        w = train()
        assert np.array_equal(w, train())
        np.save("evidence/line", w)
        print(w)
    else:
        with Pool(3) as pool:
            pool.map(process, range(1200), chunksize=1)
