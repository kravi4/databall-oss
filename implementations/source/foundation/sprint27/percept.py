from sim import *

sys.path[:0] = ["../sprint25", "../sprint26"]
from vision25 import centers, warp, image
from pixels import detect as frozen


def labels(m):
    return np.where(m == 11, 3, np.where(m == 0, 0, 1 + (m > 5))).astype(np.uint8)


def segment(im, lut):
    return cv.calcBackProject(
        [cv.cvtColor(im, cv.COLOR_BGR2YCrCb)], [1, 2], lut, [0, 256, 0, 256], 1
    )


def crops(im, mask):
    boxes = []
    patches = []
    for team in range(2):
        region = cv.inRange(mask, team + 1, team + 1)
        for x, y, w, h in centers(region):
            if not (10 <= w <= 20 and 12 <= h <= 21):
                continue
            a = x + w // 2
            b = y + h // 2
            if not (10 <= a < 470 and 16 <= b < 277):
                continue
            boxes.append([team, a, b + 18])
            patches.append(
                cv.cvtColor(im[b - 10 : b + 10, a - 10 : a + 10], cv.COLOR_BGR2GRAY)
            )
    return np.asarray(boxes), np.asarray(patches)


def development():
    bank = np.load(os.environ["D26"] + "/N.npy", mmap_mode="r")
    for i in range(1500):
        j = i % 1000
        t = (37 * i) % 401
        yield render(bank[j, t], 4000 + i, t / 25, True)


def fit():
    import torch as t
    from torch import nn

    t.set_num_threads(2)
    t.manual_seed(17)
    hist = np.zeros((4, 64, 64))
    for j, (data, m, _) in enumerate(development()):
        im = cv.cvtColor(image(data), cv.COLOR_BGR2YCrCb)
        y = labels(m)
        for k in range(4):
            hist[k] += cv.calcHist(
                [im], [1, 2], cv.inRange(y, k, k), [64, 64], [0, 256] * 2
            )
        if j == 299:
            break
    lut = np.argmax(hist * np.array([1, 2, 2, 3])[:, None, None], 0).astype("f")
    X = []
    Y = []
    B = []
    for data, m, uv in development():
        im = image(data)
        boxes, pat = crops(im, segment(im, lut))
        if len(boxes) == 0:
            continue
        d = np.linalg.norm(boxes[:, None, 1:] - uv[None, :10], axis=-1)
        ix = d.argmin(1)
        good = (d.min(1) < 4) & (ix // 5 == boxes[:, 0])
        X.extend(pat)
        Y.extend(np.where(good, ix % 5, 5))
        B.extend(np.where(good[:, None], uv[ix] - boxes[:, 1:], 0))
    x = t.tensor(np.array(X), dtype=t.float32).flatten(1) / 255
    y = t.tensor(np.array(Y))
    b = t.tensor(np.array(B), dtype=t.float32)
    net = nn.Sequential(nn.Linear(400, 48), nn.ReLU(), nn.Linear(48, 8))
    optim = t.optim.AdamW(net.parameters(), lr=0.004)
    for epoch in range(24):
        for j in t.randperm(len(x)).split(256):
            a = net(x[j])
            loss = (
                nn.functional.cross_entropy(a[:, :6], y[j])
                + 0.07 * (a[:, 6:] - b[j]).square().mean()
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
    print(len(x), float((net(x)[:, :6].argmax(1) == y).float().mean()))
    np.savez(
        D / "weights.npz",
        lut=lut,
        **{f"w{i}": a.detach().numpy() for i, a in enumerate(net.parameters())},
    )


if __name__ == "__main__" and sys.argv[1] == "fit":
    fit()


def calibrate(im):
    line = cv.inRange(im, (191, 191, 191), (255, 255, 255))
    pts = []
    for y, Y in [(43, 0), (228, 50)]:
        q = np.flatnonzero(line[y - 1 : y + 2].max(0))
        if len(q) < 120:
            continue
        if 2 < q[0] < 160:
            pts.append([47, Y, q[0] + 1])
        if 330 < q[-1] < 477:
            pts.append([94, Y, q[-1] - 1])
    # left edge of the painted key and its corners
    key = cv.inRange(im[113:165], (72, 95, 119), (107, 132, 164))
    a = np.flatnonzero(key.sum(0) > 3600)
    if len(a) > 15:
        x = a[0] - 3
        for y, Y in [(110, 17), (169, 33)]:
            q = np.flatnonzero(line[y - 2 : y + 3].sum(0) > 400)
            q = q[np.abs(q - x) < 15]
            if len(q):
                pts.append([75, Y, q[0] + 1])
        if len(pts) < 3:
            pts.append([75, 25, x])
    if len(pts) < 2:
        return None
    A = np.array(pts, float)

    def solve(A):
        X = np.c_[A[:, 0], A[:, 1] - 25, np.ones(len(A))]
        y = A[:, 2] * (1 + 0.002 * A[:, 1])
        # camera-family prior, bounded robust residuals
        prior = np.diag([1.0, 90.0, 0])
        base = prior @ np.array([10.5, 0.48, 0])
        w = np.ones(len(y))
        for _ in range(2):
            B = X.T * w
            v = np.linalg.solve(B @ X + prior, B @ y + base)
            w = 1 / (1 + ((X @ v - y) / 4) ** 2)
        return v

    if np.ptp(A[:, 0]) < 6:
        return None
    v = solve(A)
    # probe painted semicircle and three point arc near their horizontal extrema
    q = np.flatnonzero(line[136:144].sum(0) > 510)
    for cx in (65.75, 69, 81):
        u = (v[0] * cx + v[2]) / 1.05
        if len(q) and np.min(abs(q - u)) < 5:
            pts.append([cx, 25, q[np.argmin(abs(q - u))]])
    scale, shear, k = solve(np.array(pts))
    if 7.4 < scale < 14 and abs(shear) < 2:
        return np.array([scale, shear, k])


def H(v):
    scale, shear, k = v
    return np.linalg.inv([[scale, shear, k - 25 * shear], [0, 4.15, 43], [0, 0.002, 1]])


def detect(data, W):
    im = image(data)
    mask = segment(im, W["lut"])
    b, p = crops(im, mask)
    v = calibrate(im)
    a = np.full((14, 18), np.nan, "f")
    if len(b):
        latent = np.maximum(
            0,
            cv.gemm(
                p.reshape(len(p), 400).astype("f") / 255,
                W["w0"],
                1,
                None,
                0,
                flags=cv.GEMM_2_T,
            )
            + W["w1"],
        )
        result = latent @ W["w2"].T + W["w3"]
        score = result[:, :6]
        score = np.exp((score - score.max(1, keepdims=True)) * 0.7)
        score /= score.sum(1, keepdims=True)
        app = latent.reshape(len(b), 3, 16).mean(2)
        a[: len(b), :11] = np.c_[
            b[:, 0], b[:, 1:] + result[:, 6:].clip(-2, 2), score[:, :5], app
        ][:14]
        a[: len(b), 13] = 1 - score[:14, 5]
    ball = [
        (x + w / 2 + 9, y + h / 2 + 13)
        for x, y, w, h in centers(cv.inRange(mask, 3, 3))
        if 4 <= w <= 11 and 4 <= h <= 11
    ]
    if len(ball) == 1:
        a[0, 14:16] = ball[0]
    return a, cv.cvtColor(im, cv.COLOR_BGR2GRAY), v, mask


def flow(a, g, prev):
    ok = np.isfinite(a[:, 0])
    if prev is not None and ok.any():
        pts = a[ok, 1:3].copy() - np.array([0, 18], "f")
        match, status, err = cv.calcOpticalFlowPyrLK(
            g, prev, pts, None, winSize=(13, 13), maxLevel=2
        )
        valid = (status[:, 0] > 0) & (err[:, 0] < 22)
        a[np.where(ok)[0][valid], 16:] = match[valid] + [0, 18]


def stream(i):
    with (D / f"f{i}").open("rb") as f:
        for t in times:
            yield f.read(int.from_bytes(f.read(4), "little"))


def batch(item):
    import time

    i, h = item
    assert sha(D / f"f{i}") == h
    W = dict(np.load(D / "weights.npz"))
    old = []
    out = []
    cameras = []
    cost = []
    prev = None
    for tick, data in zip(times, stream(i)):
        st = time.process_time()
        a, g, v, m = detect(data, W)
        if tick % 2 == 0 and tick >= 0:
            flow(a, g, prev)
            prev = g
        mid = time.process_time()
        if tick % 2 == 0 and tick >= 0:
            raw, _ = frozen(data)
            flow(raw, g, prior if tick else None)
            prior = g
            old.append(raw)
        cost.append([mid - st, time.process_time() - mid])
        out.append(a)
        cameras.append(v if v is not None else [np.nan] * 3)
        if tick == 0:
            cv.imwrite(str(D / f"seg{i}.png"), m)
    np.savez(D / f"p{i}.npz", a=out, v=cameras, old=old, cost=cost)


def smoke():
    W = dict(np.load(D / "weights.npz"))
    acc = []
    bank = np.load(os.environ["D26"] + "/N.npy", mmap_mode="r")
    for i in range(100):
        data, m, u = render(bank[1050 + i, 100], 6000 + i, 4, True)
        a, g, v, q = detect(data, W)
        ok = a[:, 0] >= 0
        if v is None or not ok.any():
            continue
        d = np.linalg.norm(a[ok, None, 1:3] - u[None, :10], axis=-1)
        j = d.argmin(1)
        acc.append(
            [
                ok.sum(),
                (j % 5 == a[ok, 3:8].argmax(1)).mean(),
                np.median(
                    np.linalg.norm(
                        warp(H(v), a[ok, 1:3]) - bank[1050 + i, 100, j], axis=-1
                    )
                ),
                (q == labels(m)).mean(),
            ]
        )
    print(len(acc), np.mean(acc, 0))


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        smoke()
    if sys.argv[1] == "extract":
        with Pool(6) as pool:
            pool.map(batch, enumerate(json.load(open("evidence/frames.json"))))
