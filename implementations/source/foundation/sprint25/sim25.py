import numpy as np, os, hashlib, json, cv2 as cv
from pathlib import Path

cv.setNumThreads(1)
D = Path(os.environ["V25"])


def generate():
    n = 1200
    r = np.arange(n)
    u = np.stack([np.random.default_rng(i).random(300) for i in range(625000, 626200)])
    order = lambda i: u[:, i : i + 5].argsort(1)
    pick = lambda x, i: x[r[:, None], i]
    cap = lambda x, h: x * np.minimum(
        1, h / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    )
    home = (
        np.array([[60, 24], [73, 9], [73, 40], [84, 5], [84, 44]])
        + 6 * u[:, 15:25].reshape(n, 5, 2)
        - 3
    )
    speed = 0.9 + 0.65 * u[:, 25:35, None]
    match = order(10)
    o = order(0)
    d = order(5)
    call = 1 + (u[:, 36] * 5).astype(int)
    start = 15 + (u[:, 37] * 13).astype(int)
    plays = []
    for j in (50, 140):
        a = u[:, j : j + 90]
        p = home + 4 * (a[:, :10].reshape(n, 5, 2) - 0.5)
        b = pick(p, match) + [2, 0]
        v = np.zeros_like(p)
        w = v.copy()
        order1 = order(j + 10)
        order2 = order(j + 15)
        dest = pick(home, order1)
        target2 = pick(home, order2)
        frames = []
        visible = []
        for t in range(81):
            # double curl with staggered cuts and late reversal
            gate = np.clip((t - 10 * a[:, 20:25, None]) / 30, 0, 1)
            gate2 = np.clip((t - 41 - 10 * a[:, 25:30, None]) / 24, 0, 1)
            goal = (1 - gate) * home + (gate - gate2) * dest + gate2 * target2
            goal += 5 * np.sin(0.112 * t + 6.28 * a[:, 30:40].reshape(n, 5, 2))
            goal[:, 1, 1] = 25 + 18 * np.cos(0.078 * t)
            goal[:, 2, 1] = 25 - 18 * np.cos(0.078 * t)
            v = cap(0.68 * v + cap(0.14 * (goal - p), 0.59), speed[:, :5])
            p = np.clip(p + v, [49, 1], [93, 49])
            k = min(t // 16, 4)
            f = min(t % 16 / 4, 1)
            ball = (1 - f) * p[r, order1[:, max(0, k - 1)]] + f * p[r, order1[:, k]]
            idx = match.copy()
            on = (t >= start) & (t < start + 33)
            sw = on & (call == 1)
            idx[sw, 1:3] = idx[sw, 1:3][:, ::-1]
            trap = on & (call == 2)
            idx[trap, 4] = idx[trap, 1]
            for tau in [0, 11, 23]:
                rot = on & (call == 3) & (t >= start + tau)
                idx[rot] = np.roll(idx[rot], -1, 1)
            mark = pick(p, idx)
            target = mark + cap([89, 25] - mark, 1.9 + 1.9 * u[:, 40:45, None])
            help = on & (call == 4)
            target[help, 3] = ball[help]
            zone = on & (call == 5)
            target[zone] = 0.45 * home[zone] + 0.55 * target[zone]
            w = cap(0.64 * w + cap((target - b) * 0.26, 0.73), speed[:, 5:])
            b = np.clip(b + w, [49, 1], [93, 49])
            frames.append(np.concatenate([pick(p, o), pick(b, d), ball[:, None]], 1))
        plays.append(np.stack(frames, 1).astype("f"))
    x = plays[1]
    center = x[:, 1, 10].copy()
    for frame in x[:, 1:].transpose(1, 0, 2, 3):
        center += cap((frame[:, 10] - center) * 0.25, 1.1)
        loc = frame[:, :10]
        sep = loc[:, :, None] - loc[:, None]
        oc = ((abs(sep[..., 0]) < 1.7) & (sep[..., 1] < 0) & (sep[..., 1] > -6)).any(2)
        visible.append(
            (abs(loc[:, :, 0] - center[:, None, 0]) < 20)
            & (abs(loc[:, :, 1] - center[:, None, 1]) < 22)
            & ~oc
        )
    assert (
        len(set(a.tobytes() for a in x)) == 1200
        and np.isfinite(x).all()
        and np.linalg.norm(np.diff(x[:, :, :10], axis=1), axis=-1).max() < 1.56
    )
    return dict(
        x=x[:, 1:],
        initial=x[:, 0],
        ref=plays[0][:, 36],
        call=call,
        visible=np.stack(visible, 1),
        ids=order(250) + 5 * (u[:, 256:257] < 0.5),
        roster=400000 + 10 * r[:, None] + np.c_[o, 5 + d],
    )


def camera(i, t, ball):
    cut = t >= 6 + i % 6
    scale = 10.7 + 1.9 * np.sin(i + t * 0.27)
    center = 72 + np.clip((ball[0] - 72) * 0.43, -6, 6)
    skew = 0.13 if cut else -0.16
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
    for x, y in px([[61, 0], [83, 0], [61, 50], [83, 50]]):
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
            im, (x - 5, y - 33), (x + 5, y - 33), (35 + 40 * ((j * 3 + i) % 5),) * 3, 3
        )
    cv.circle(im, tuple(uv[10] - [9, 13]), 4, (5, 115, 242), -1)
    if (i + t) % 4 == 0:
        im = cv.blur(im, (3, 1))
    return cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 76 + i % 17])[1].tobytes()


def frames(z, i):
    return [
        render(f, i, t - 1)
        for t, f in enumerate([z["ref"][i], z["initial"][i], *z["x"][i, 4::5]])
    ]


if __name__ == "__main__":
    z = generate()
    assert all(np.array_equal(z[k], v) for k, v in generate().items())
    f = D / "M.npz"
    with f.open("xb") as out:
        np.savez(out, **z)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    paths = {}
    for i in range(1200):
        p = D / f"m{i}.bin"
        with p.open("xb") as fp:
            for data in frames(z, i):
                fp.write(len(data).to_bytes(4, "little") + data)
        paths[p.name] = sha(p)
    Path("evidence/seal.json").write_text(json.dumps(dict(sha=sha(f), frames=paths)))
