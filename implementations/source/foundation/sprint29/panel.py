import numpy as np, cv2 as cv, os, hashlib, json, sys
from pathlib import Path
from multiprocessing import Pool

cv.setNumThreads(1)
D = Path(os.environ["D27"])
times = np.arange(0, 401, 2)
grid = np.arange(3, 401, 10)
assert not set(times) & set(grid)


def generate():
    n = 1200
    r = np.arange(n)
    u = np.stack([np.random.default_rng(i).random(100) for i in range(929000, 930200)])
    order = lambda j: u[:, j : j + 5].argsort(1)
    pick = lambda a, j: a[r[:, None], j]
    cap = lambda a, b: a * np.minimum(
        1, b / np.linalg.norm(a, axis=-1, keepdims=True).clip(0.001)
    )
    base = (
        np.array([[57, 24], [72, 9], [72, 41], [84, 6], [84, 44]])
        + 7 * u[:, :10].reshape(n, 5, 2)
        - 3.5
    )
    p = base.copy()
    idx = order(10)
    d = pick(p, idx) + [2, 0]
    v = p * 0
    w = v.copy()
    o = order(15)
    h = order(20)
    call = (u[:, 25] * 5).astype(int) + 1
    speed = 11 + 6 * u[:, 26:31, None]
    a = pick(base, order(31))
    b = pick(base, order(36))
    q = order(41)
    frames = []
    for t in range(-50, 401):
        sec = t / 50
        turn = sec - u[:, 46:51, None] * 1.15
        # two-stage weave through a staggered handoff, then backdoor reversal
        gate = np.clip((turn - 0.4) / 2.2, 0, 1)
        g = np.clip((turn - 3) / 1.4, 0, 1)
        end = np.clip((turn - 5.4) / 2, 0, 1)
        goal = base * (1 - gate + end) + a * (gate - g) + b * (g - end)
        goal[:, 1:3, :] = goal[:, 1:3, :] * (1 - g[:, 1:3] + end[:, 1:3]) + np.array(
            [79, 25]
        ) * (g[:, 1:3] - end[:, 1:3])
        goal[:, 3, 0] = 69 + 14 * np.sin(1.45 * sec + u[:, 72])
        goal[:, 0, 1] = 25 + 17 * np.sin(sec + u[:, 73])
        goal[:, 4] = np.where(
            ((sec > 3) & (sec < 4.6)), goal[:, 0] + [1, 2], goal[:, 4]
        )
        goal += np.sin(turn * 2.12 + u[:, 51:61].reshape(n, 5, 2) * 6) * 4
        v = cap(v + cap(12 * (goal - p) - 5 * v, 43) / 50, speed)
        p = np.clip(p + v / 50, [49, 1], [93, 49])
        k = max(0, min(t // 80, 4))
        f = min((max(0, t) % 80) / 16, 1)
        ball = (1 - f) * p[r, q[:, max(0, k - 1)]] + f * p[r, q[:, k]]
        match = idx.copy()
        on = (sec > 2 + u[:, 61]) & (sec < 6)
        for dt in [0, 0.64, 1.8]:
            sel = on & (call == 3) & (sec > 2 + u[:, 61] + dt)
            match[sel] = np.roll(match[sel], 1, 1)
        sw = on & (call == 1)
        match[sw, :2] = match[sw, :2][:, ::-1]
        trap = on & (call == 2)
        match[trap, 3] = match[trap, 2]
        mark = pick(p, match)
        want = mark + cap([89, 25] - mark, 2.4)
        help = on & (call == 4)
        want[help, 4] = ball[help]
        zone = on & (call == 5)
        want[zone] = 0.5 * base[zone] + 0.5 * want[zone]
        w = cap(w + cap(19 * (want - d) - 6 * w, 52) / 50, speed)
        d = np.clip(d + w / 50, [49, 1], [93, 49])
        frames.append(np.concatenate([pick(p, o), pick(d, h), ball[:, None]], 1))
    x = np.stack(frames, 1).astype("f")
    assert (
        np.isfinite(x).all()
        and len(set(map(lambda a: hashlib.sha256(a).digest(), x))) == n
    )
    return dict(
        x=x,
        ids=order(65)[:, :2] + 5 * (u[:, 70:71] < 0.5),
        call=call,
        times=times,
        grid=grid,
        roster=10 * r[:, None] + np.c_[o, 5 + h],
    )


def camera(i, t, ball):
    cut = t >= 5 + i % 7
    scale = 10.35 + 1.83 * np.cos(0.39 * t + i * 1.82) + 0.36 * np.sin(t + 0.6 * i)
    center = (
        71
        + np.clip((ball[0] - 72) * 0.3, -4, 4)
        + 2.1 * np.cos(0.7 * t + i)
        + (-1.7 if cut else 1.7)
    )
    skew = (0.51 if cut else -0.36) + 0.17 * np.sin(0.52 * t + i)
    return np.array(
        [
            [scale, skew + 240 * 0.002, 240 - scale * center - 25 * skew],
            [0, 4.15, 43],
            [0, 0.002, 1.0],
        ]
    )


def render(frame, i, t, labels=False):
    H = camera(i, t, frame[10])

    def px(q):
        p = np.c_[q, np.ones(len(q))] @ H.T
        return np.rint(p[:, :2] / p[:, 2:]).astype("int32")

    im = np.full((288, 480, 3), (40, 30, 25), np.uint8)

    def poly(q, color):
        cv.fillConvexPoly(im, px(q), color)

    poly([[0, 0], [94, 0], [94, 50], [0, 50]], (152, 193, 224))
    poly([[75, 17], [94, 17], [94, 33], [75, 33]], (95, 123, 153))
    for q in [
        [[47, 0], [94, 0], [94, 50], [47, 50]],
        [[94, 17], [75, 17], [75, 33], [94, 33]],
    ]:
        cv.polylines(im, [px(q)], True, (245, 245, 245), 2)
    theta = np.linspace(0, 6.28, 81)
    for cx, rad in [(88.75, 23), (75, 6), (47, 6), (88.75, 1)]:
        arc = np.c_[cx + rad * np.cos(theta), 25 + rad * np.sin(theta)]
        cv.polylines(im, [px(arc[arc[:, 0] < 94])], False, (242, 242, 242), 1)
    mask = np.zeros(im.shape[:2], np.uint8) if labels else None
    uv = px(frame)
    for j in frame[:10, 1].argsort():
        j = int(j)
        x, y = map(int, uv[j])
        team = j // 5
        length = 18 + (j * i + j + i) % 3 - 1
        w = 7 + (i + j) % 2
        stride = int(4 * np.sin(j + 5 * t))
        a = y - length
        cv.ellipse(im, (x + 4, y), (12, 3), 0, 0, 360, (106, 119, 134), -1)
        for sign in [-1, 1]:
            cv.line(
                im,
                (x + sign * 3, a + 6),
                (x + sign * 4 + stride, a + 11),
                (47, 40, 42),
                4,
            )
            cv.line(
                im,
                (x + sign * 4 + stride, a + 11),
                (x + sign * (6 + stride), y),
                (37, 39, 40),
                3,
            )
            cv.line(
                im, (x + sign * 6, a - 5), (x + sign * 10, a + stride), (65, 96, 129), 3
            )
        skin = 50 + ((j + i) * 19) % 70
        cv.circle(im, (x, a - 13), 5, (skin, skin + 24, skin + 48), -1)
        color = [(188, 56 + i % 40, 27), (34, 32 + i % 35, 199)][team]
        if i % 7 == 0:
            color = [(152, 92, 61), (65, 55, 165)][team]
        cv.rectangle(im, (x - w, a - 8), (x + w, a + 8), color, -1)
        font = cv.FONT_HERSHEY_DUPLEX if (i + j) % 3 == 0 else 0
        cv.putText(
            im,
            str(j % 5 + 1),
            (x - 5, a + 5),
            font,
            0.48,
            (255, 255, 255),
            1,
            cv.LINE_AA,
        )
        if (int(t * 3) + 3 * j + i) % 13 < 4:
            cv.line(im, (x - 6, a), (x + 6, a + 3), color, 4)
        if labels:
            cv.rectangle(mask, (x - w, a - 8), (x + w, a + 8), j + 1, -1)
    cx, cy = tuple(uv[10] - [9, 13])
    cv.circle(im, (cx, cy), 4, (7, 111, 246), -1)
    if labels:
        cv.circle(mask, (cx, cy), 4, 11, -1)
    cv.rectangle(im, (101, 249), (390, 280), (48, 38, 37), -1)
    cv.putText(
        im,
        "HOME    84      AWAY    82      Q4",
        (117, 269),
        0,
        0.47,
        (231, 236, 239),
        1,
    )
    if 5 < t < 8 and i % 4 == 0:
        cv.rectangle(im, (0, 103), (192, 213), (42, 47, 52), -1)
        cv.putText(im, "REPLAY", (21, 145), 0, 0.68, (236, 233, 240), 1)
        if labels:
            mask[103:214, :193] = 0
    if (i + int(t * 3)) % 5 == 0:
        im = cv.blur(im, (3, 2))
    im = cv.convertScaleAbs(im, alpha=0.92 + 0.079 * np.sin(i + t * 0.5), beta=4)
    data = cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 62 + i % 25])[1].tobytes()
    return (data, mask, uv) if labels else data


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


R = Path(os.environ["D29"])


def movie(i):
    from percept import detect, flow

    W = dict(np.load(D / "weights.npz"))
    T = np.load(R / "P.npy", mmap_mode="r")[i]
    a = []
    v = []
    truth = []
    vis = []
    uv = []
    prev = None
    with (R / f"f{i}").open("wb") as f:
        for j in times:
            x = T[50 + j]
            data, m, u = render(x, i, j / 25, True)
            f.write(len(data).to_bytes(4, "little") + data)
            p, g, b, _ = detect(data, W)
            flow(p, g, prev)
            prev = g
            a.append(p)
            v.append(b if b is not None else [np.nan] * 3)
            h = camera(i, j / 25, x[10])
            truth.append([*h[0, :2], h[0, 2] + 25 * h[0, 1]])
            inside = ((u[:10] >= 0) & (u[:10] < [480, 288])).all(1)
            vis.append(inside & (np.bincount(m.ravel(), minlength=12)[1:11] >= 60))
            uv.append(u[:10])
    np.savez(R / f"p{i}", a=a, v=v)
    np.savez(R / f"t{i}", h=truth, visible=vis, uv=uv)
    return sha(R / f"f{i}")


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        z = generate()
        assert all(np.array_equal(v, z[k]) for k, v in generate().items())
        orig = np.load(D / "O.npy", mmap_mode="r")
        assert not set(hashlib.sha256(x).digest() for x in orig) & set(
            hashlib.sha256(x).digest() for x in z["x"]
        )
        np.save(R / "P.npy", z.pop("x"))
        np.savez(R / "groups.npz", **z)
        Path("evidence/seal.json").write_text(
            json.dumps(
                {
                    p.name: sha(p)
                    for p in [
                        Path("plan.md"),
                        Path("panel.py"),
                        R / "P.npy",
                        R / "groups.npz",
                    ]
                }
            )
        )
    else:
        sys.path.insert(0, "../sprint27")
        with Pool(5) as pool:
            hashes = list(pool.imap(movie, range(1200), chunksize=2))
        Path("evidence/frames.json").write_text(json.dumps(hashes))
