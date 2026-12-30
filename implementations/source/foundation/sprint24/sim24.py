import numpy as np, os, hashlib, json
from pathlib import Path


def generate():
    n = 1200
    r = np.arange(n)
    u = np.stack([np.random.default_rng(i).random(700) for i in range(524000, 525200)])
    order = lambda i: u[:, i : i + 5].argsort(1)
    o, d, m = map(order, [0, 5, 10])
    pick = lambda x, i: x[r[:, None], i]
    cap = lambda x, h: x * np.minimum(
        1, h / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    )
    home = (
        np.array([[59, 25], [71, 10], [71, 40], [84, 6], [84, 44]])
        + 6 * u[:, 15:25].reshape(n, 5, 2)
        - 3
    )
    vmax = 0.96 + 0.60 * u[:, 25:35, None]
    plays = []
    for j in range(50, 590, 90):
        a = u[:, j : j + 90]
        call = 1 + (a[:, 0] * 5).astype(int)
        start = 19 + (a[:, 1] * 16).astype(int)
        stop = start + 26 + (a[:, 2] * 14).astype(int)
        p = home + 4 * a[:, 3:13].reshape(n, 5, 2) - 2
        b = pick(p, m) + [2, 0]
        v = np.zeros_like(p)
        w = v.copy()
        dest = pick(home, order(j + 13))
        play = order(j + 18)
        frames = []
        edges = []
        events = []
        actors = []
        for t in range(-15, 81):
            f = np.clip((t - 5 - 14 * a[:, 23:28, None]) / 36, 0, 1)
            goal = (
                home
                + (dest - home) * (0.5 - 0.5 * np.cos(np.pi * f))
                + np.sin(0.13 * t + a[:, 28:38].reshape(n, 5, 2) * 6) * 4
            )
            screen = (t >= start - 8) & (t < start)
            cut = (t >= start) & (t < start + 13)
            goal[r, play[:, 1]] = np.where(
                screen[:, None], p[r, play[:, 0]] + [2, -1], goal[r, play[:, 1]]
            )
            goal[r, play[:, 2]] = np.where(cut[:, None], [86, 25], goal[r, play[:, 2]])
            v = cap(0.73 * v + cap(0.12 * (goal - p), 0.49), vmax[:, :5])
            p = np.clip(p + v, [1, 1], [93, 49])
            ball = p[r, play[:, min((t + 15) // 20, 4)]]
            active = (t >= start) & (t < stop)
            idx = m.copy()
            sw = active & (call == 1)
            idx[sw, :2] = m[sw, :2][:, ::-1]
            trap = active & (call == 2)
            idx[trap, 2] = idx[trap, 0]
            for off in [0, 10, 20]:
                rot = active & (call == 3) & (t >= start + off)
                idx[rot] = np.roll(idx[rot], 1, axis=1)
            mark = pick(p, idx)
            target = mark + cap([89, 25] - mark, 2 + 2 * u[:, 35:40, None])
            help = active & (call == 4)
            lost = active & (call == 5)
            target[help, 3] = 0.7 * ball[help] + 0.3 * np.array([89, 25])
            target[lost, 4] = [83, 25]
            fake = screen & (u[:, 610] > 0.45)
            target[fake, 0] = 0.5 * (target[fake, 0] + target[fake, 1])
            w = cap(0.62 * w + cap((target - b) * 0.23, 0.75), vmax[:, 5:])
            b = np.clip(b + w, [1, 1], [93, 49])
            lab = pick(o.argsort(1), idx)
            lab[help, 3] = 5
            lab[lost, 4] = 5
            edges.append(pick(lab, d))
            ev = np.stack(
                [
                    screen,
                    cut,
                    *[active & (call == k) for k in range(1, 6)],
                    (t >= stop) & (t < stop + 9),
                ],
                1,
            )
            part = np.zeros((n, 10), bool)
            part[:, :5] = (
                (play[:, :2, None] == np.arange(5)).any(1) & screen[:, None]
            ) | ((play[:, 2, None] == np.arange(5)) & cut[:, None])
            changed = idx != m
            changed[help, 3] = 1
            changed[lost, 4] = 1
            part[:, 5:] = changed | (((t >= stop) & (t < stop + 9))[:, None])
            events.append(ev)
            actors.append(np.c_[pick(part[:, :5], o), pick(part[:, 5:], d)])
            frames.append(np.concatenate([pick(p, o), pick(b, d), ball[:, None]], 1))
        plays.append(np.stack(frames, 1).astype("f"))
    x = np.stack(plays, 1)
    x[u[:, 620] < 0.5, ..., 0] = 94 - x[u[:, 620] < 0.5, ..., 0]
    ids = order(630) + 5 * (u[:, 640:641] < 0.5)
    assert (
        len({i.tobytes() for i in x.reshape(-1, 96, 11, 2)}) == 7200
        and np.isfinite(x).all()
    )
    assert (
        (x >= 0).all()
        and (x <= [94, 50]).all()
        and np.linalg.norm(np.diff(x[:, :, :, :10], axis=2), axis=-1).max() < 1.57
    )
    z = x[:, -1, 16:]
    center = z[:, 0, 10].copy()
    vis = []
    for frame in z.transpose(1, 0, 2, 3):
        center += cap((frame[:, 10] - center) * 0.25, 1.1)
        loc = frame[:, :10]
        sep = loc[:, :, None] - loc[:, None]
        blocked = (
            (abs(sep[..., 0]) < 1.7) & (sep[..., 1] < 0) & (sep[..., 1] > -6)
        ).any(2)
        vis.append(
            (abs(loc[:, :, 0] - center[:, None, 0]) < 20)
            & (abs(loc[:, :, 1] - center[:, None, 1]) < 22)
            & ~blocked
        )
    return dict(
        x=z,
        initial=x[:, -1, 15],
        pre=x[:, -1, :16:2],
        hist=x[:, :5, 16::2],
        ids=ids,
        edge=np.stack(edges, 1)[:, 16:],
        event=np.stack(events, 1)[:, 16:],
        actor=np.stack(actors, 1)[:, 16:],
        visible=np.stack(vis, 1),
        call=call,
        roster=300000 + 10 * r[:, None] + np.c_[o, 5 + d],
    )


if __name__ == "__main__":
    z = generate()
    assert all(np.array_equal(z[k], v) for k, v in generate().items())
    f = Path(os.environ["Z"]) / "L.npz"
    with f.open("xb") as out:
        np.savez(out, **z)
    f.chmod(0o400)
    Path("evidence/seal.json").write_text(
        json.dumps(
            dict(
                sha=hashlib.sha256(f.read_bytes()).hexdigest(), rosters=1200, plays=7200
            )
        )
    )
