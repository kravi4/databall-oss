import numpy as np, cv2 as cv, os, hashlib, json, sys
from pathlib import Path
from multiprocessing import Pool

cv.setNumThreads(1)
D = Path(os.environ["D26"])
times = np.unique(np.r_[0:401:2, 0:401:5])
grid = np.arange(3, 401, 10)
assert not set(times) & set(grid)


def generate():
    n = 1200
    r = np.arange(n)
    u = np.stack([np.random.default_rng(i).random(100) for i in range(726000, 727200)])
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
    for t in range(401):
        sec = t / 50
        turn = sec - u[:, 46:51, None] * 0.8
        # two-stage weave through a staggered handoff, then backdoor reversal
        gate = np.clip((turn - 0.4) / 2.2, 0, 1)
        g = np.clip((turn - 3) / 1.4, 0, 1)
        end = np.clip((turn - 5.4) / 2, 0, 1)
        goal = base * (1 - gate + end) + a * (gate - g) + b * (g - end)
        goal[:, 1:3, :] = goal[:, 1:3, :] * (1 - g[:, 1:3] + end[:, 1:3]) + np.array(
            [79, 25]
        ) * (g[:, 1:3] - end[:, 1:3])
        goal += np.sin(turn * 1.9 + u[:, 51:61].reshape(n, 5, 2) * 6) * 4
        v = cap(v + cap(12 * (goal - p) - 5 * v, 43) / 50, speed)
        p = np.clip(p + v / 50, [49, 1], [93, 49])
        k = min(t // 80, 4)
        f = min((t % 80) / 16, 1)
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
    cut = t >= 6 + i % 6
    scale = 10.15 + 1.85 * np.sin(i + t * 0.27)
    center = 72 + np.clip((ball[0] - 72) * 0.43, -6, 6)
    skew = 0.28 if cut else -0.23
    return np.array(
        [
            [scale, skew + 240 * 0.002, 240 - scale * center - 25 * skew],
            [0, 4.15, 43],
            [0, 0.002, 1.0],
        ]
    )


def render(frame, i, t):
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
    # high contrast sideline calibration marks
    for x, y in [] if i % 6 == 0 else px([[61, 0], [83, 0], [61, 50], [83, 50]]):
        cv.circle(im, (x, y), 5, (244, 242, 4), -1)
    uv = px(frame)
    for j in frame[:10, 1].argsort():
        j = int(j)
        x, y = map(int, uv[j])
        team = j // 5
        cv.ellipse(im, (x, y), (9, 2), 0, 0, 360, (111, 130, 142), -1)
        for sign in [-1, 1]:
            cv.line(im, (x + sign * 3, y - 11), (x + sign * 6, y), (42, 42, 44), 4)
        cv.circle(im, (x, y - 30), 5, (40, 65, 108), -1)
        cv.rectangle(
            im,
            (x - 7, y - 26),
            (x + 7, y - 10),
            [(200, 55, 22), (36, 32, 203)][team],
            -1,
        )
        cv.putText(
            im,
            str(j % 5 + 1),
            (x - 5, y - 13),
            cv.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv.LINE_AA,
        )
        cv.line(
            im, (x - 5, y - 33), (x + 5, y - 33), (65 + 17 * ((j * 3 + i) % 5),) * 3, 3
        )
        if (int(t * 2) + i + 3 * j) % 11 < 2:
            cv.rectangle(
                im,
                (x - 6, y - 17),
                (x + 6, y - 13),
                [(200, 55, 22), (36, 32, 203)][team],
                -1,
            )
    cv.circle(im, tuple(uv[10] - [9, 13]), 4, (5, 115, 242), -1)
    if (i + int(t * 3)) % 4 == 0:
        im = cv.blur(im, (3, 2))
    return cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 69 + i % 17])[1].tobytes()


def movie(i):
    z = np.load(D / "N.npy", mmap_mode="r")
    with (D / f"f{i}").open("xb") as out:
        for t in times:
            frame = render(z[i, t], i, t / 25)
            out.write(len(frame).to_bytes(4, "little") + frame)
    return sha(D / f"f{i}")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        z = generate()
        assert all(np.array_equal(z[k], v) for k, v in generate().items())
        np.save(D / "N.npy", z.pop("x"))
        np.savez(D / "group.npz", **z)
        Path("evidence/seal.json").write_text(
            json.dumps({k: sha(D / k) for k in ["N.npy", "group.npz"]})
        )
    else:
        with Pool(6) as pool:
            hashes = pool.map(movie, range(1200))
        Path("evidence/frames.json").write_text(json.dumps(hashes))
