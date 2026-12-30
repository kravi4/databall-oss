from panel import *
import time

# row samples from both arcs, lane and vertical court boundaries
Y = np.r_[
    np.arange(6, 45, 1.5),
    np.arange(20, 31),
    np.arange(20, 31),
    np.arange(19, 32, 2),
    [1, 10, 25, 40, 49] * 2,
]
V = np.rint((43 + 4.15 * Y) / (1 + 0.002 * Y)).astype(int)
Y = (V - 43) / (4.15 - 0.002 * V)
X = np.r_[
    88.75 - np.sqrt(529 - (Y[:26] - 25) ** 2),
    75 - np.sqrt(36 - (Y[26:37] - 25) ** 2),
    75 + np.sqrt(36 - (Y[37:48] - 25) ** 2),
    [75] * 7,
    [47] * 5,
    [94] * 5,
]
M = np.stack([X - 65.75, Y - 25, np.ones_like(X)], 1) / (1 + 0.002 * Y[:, None])
# coarse search for best arc offset followed by scale and shear refinement
templates = np.array(
    [
        [a, b, c]
        for a in (8.8, 10.7, 12.2)
        for b in (0.09, 0.94)
        for c in range(28, 303, 4)
    ]
)


def idx(t, n):
    return np.clip(np.rint(t @ M[:n].T), 0, 479).astype(int) + 480 * np.arange(n)


ix = idx(templates, 26)


def solve(line):
    n = len(X)
    white = line[:, V, :] > 0
    xs = np.arange(480)
    left = np.maximum.accumulate(np.where(white, xs, -999), axis=2)
    right = np.minimum.accumulate(np.where(white, xs, 999)[:, :, ::-1], axis=2)[
        :, :, ::-1
    ]
    d = np.where(xs - left <= right - xs, left, right) - xs
    coarse = np.maximum(0, 1 - abs(d[:, :26]) / 6).reshape(len(line), -1)
    L = np.arange(len(line))[:, None]
    val = coarse[L, ix.ravel()].reshape(len(line), len(ix), 26).sum(2)
    k = val.argmax(1)
    t = templates[k].copy()
    for width in (7, 4, 3, 2):
        u = t @ M.T
        dx = d.reshape(len(t), -1)[L, idx(t, n)] + np.rint(u) - u
        w = ((u > 1) & (u < 478)) / (1 + (dx / width) ** 2) ** 2
        Q = M.T * w[:, None]
        t += np.linalg.solve(Q @ M + np.diag([0.4, 0.4, 0.01]), Q @ dx[..., None])[
            ..., 0
        ]
    t[:, 2] -= 65.75 * t[:, 0]
    return np.c_[t, w.sum(1)]


def white(im):
    floor = np.partition(im[56:216:8, ::8, 0].flatten(), 990)[990]
    return cv.inRange(im, (int(floor) + 22, 160, 170), (255, 255, 255))


def extract(i):
    while not (R / f"t{i}.npz").exists():
        time.sleep(1)
    f = R / f"f{i}"
    with f.open("rb") as fp:
        lines = []
        shift = []
        prev = None
        for j in range(201):
            im = cv.imdecode(
                np.frombuffer(fp.read(int.from_bytes(fp.read(4), "little")), np.uint8),
                1,
            )
            l = white(im)
            lines.append(l)
            speed = 0
            if j:
                pts = cv.goodFeaturesToTrack(prev, 28, 0.05, 16)
                if pts is not None:
                    end, ok, err = cv.calcOpticalFlowPyrLK(
                        prev, l, pts, None, winSize=(17, 17), maxLevel=1
                    )
                    valid = (ok[:, 0] > 0) & (err[:, 0] < 26)
                    if valid.sum() > 2:
                        speed = np.median((end - pts)[valid, 0, 0])
            shift.append(speed)
            prev = l
    np.save(R / f"v{i}", np.c_[solve(np.stack(lines)), shift])


def dev(i):
    with (D / f"f{i}").open("rb") as f:
        lines = []
        for j in np.unique(np.r_[0:401:2, -50:0:10, 0:401:5]):
            data = f.read(int.from_bytes(f.read(4), "little"))
            if j < 0 or j % 2:
                continue
            lines.append(white(cv.imdecode(np.frombuffer(data, np.uint8), 1)))
    a = solve(np.stack(lines))
    h = np.load(Path(os.environ["D28"]) / f"g{i}.npz")["h"]
    return np.c_[
        np.max(
            abs(
                (a[:, :3] - h)
                @ np.array([[55, 90, 55, 90], [-20, 20, 20, -20], [1] * 4])
            ),
            1,
        )
        / 10,
        a[:, 3],
    ]


if __name__ == "__main__":
    with Pool(3) as pool:
        if sys.argv[1] == "dev":
            q = np.concatenate(pool.map(dev, range(30)))
            print(
                np.percentile(q, [25, 50, 75, 90, 95, 99], axis=0), np.mean(q[:, 0] > 2)
            )
        else:
            pool.map(extract, range(1200), chunksize=1)
