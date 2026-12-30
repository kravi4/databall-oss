import numpy as np, hashlib, json, os
from pathlib import Path

O = Path(os.environ.get("O", "../../var/foundation10"))


def norm(x):
    return np.linalg.norm(x, axis=-1, keepdims=True)


def cap(x, m):
    return x * np.minimum(1, m / (norm(x) + 1e-9))


# (transition, screen, switch, weak-side cut)
sets = [
    [(0, 1, 0, 0), (1, 0, 0, 1), (0, 0, 0, 1), (0, 1, 1, 0)],
    [(1, 1, 0, 0), (0, 1, 0, 1)],
    [(1, 1, 1, 0), (0, 1, 1, 1)],
]


def play(seed, config, speed=18, acc=32):
    r = np.random.default_rng(seed)
    trans, screen, switch, cut, style = config
    speed = r.uniform(14, 18, (10, 1))
    speed[[0, 1, 5, 6]] = r.uniform(16, 18, (4, 1))
    acc = r.uniform(26, 32, (10, 1))
    for attempt in range(500):
        home = np.array(
            [[57, 25], [68, 6], [68, 44], [80, 12], [72, 31]], float
        ) + r.uniform(-3, 3, (5, 2))
        a = home - [r.uniform(29, 41) * trans, 0]
        p = np.vstack([a, a + [4 + 4 * trans, 0]])
        v = p * 0
        v[5:, 0] = 12 * trans
        jump = int(r.integers(14, 24))
        offset = r.uniform(-6, 6, 2)
        broken = r.random() < 0.30
        frames = []
        marks = []
        start = r.integers(12, 16) if trans else r.integers(5, 10)
        for t in range(40):
            u = t - start
            target = home.copy()
            if screen:
                if u >= 0:
                    target[4] = [61, 28] if u < 8 else [84, 23]
                if u >= 5:
                    target[0] = [72, 33] if u < 17 else [78, 34]
            else:
                target[0] += [min(t, 18), -6]
            if cut and u > 6:
                target[1] = [85, 25] if u < 17 else [78, 41]
            if style == 1 and u >= 2:
                target[2] = [82, 36] if u < 11 else [64, 43]
            if style == 2 and u >= 1:
                target[3] = [66, 18] if u < 10 else [82, 9]
            if style == 3 and u >= 0:
                target[3] = [62, 19] if u < 9 else [76, 6]
                target[2] = [78, 39] if u < 14 else [86, 27]
            if t >= jump:
                target[2] += offset
                if broken:
                    target[0] = [65, 15] + offset
                if style >= 4:
                    target[1] = [84, 22] if t < jump + 8 else [76, 7]
                if style in (4, 6):
                    target[4] = [70, 29] if t < jump + 5 else [84, 32]
                if style == 6:
                    target[3] = [77, 35] if t < jump + 7 else [69, 42]
            assign = np.arange(5)
            if switch and u >= 7:
                assign[[0, 4]] = [4, 0]
            if style == 3 and switch and u >= 11:
                assign[[1, 3]] = assign[[3, 1]]
            if style >= 4 and t >= jump + 2:
                assign[[1, 4]] = assign[[4, 1]]
            if style == 6 and t >= jump + 6:
                assign[[0, 2, 3]] = assign[[2, 3, 0]]
            marks.append(assign.copy())
            opp = p[assign] + v[assign] * 0.5 + cap(np.array([89, 25]) - p[assign], 3.5)
            if style == 1:
                opp[4] = 0.6 * opp[4] + 0.4 * np.array([83, 25])
            if style == 2 and 5 <= u <= 10:
                opp[4] = p[0] + [3, 3]
                marks[-1][4] = -1
            if broken and jump <= t < jump + 4:
                opp[2] = p[2] + offset
                marks[-1][2] = -1
            if style >= 4 and jump - 2 <= t < jump + 2:
                opp[3] = p[0] + [2, -3]
                marks[-1][3] = -1
            delta = (p + 0.18 * v)[:, None] - (p + 0.18 * v)
            rep = (
                delta / (norm(delta) + 0.01) * np.maximum(0, 4 - norm(delta)) * 7
            ).sum(1)
            wish = cap(2 * (np.vstack([target, opp]) - p) + rep, speed)
            v = cap(v + cap(wish - v, acc * 0.2), speed)
            p = p + 0.2 * v
            frames.append(p)
        x = np.stack(frames)
        i, j = np.triu_indices(10, 1)
        if (x < 0).any() or (x > [94, 50]).any() or norm(x[:, i] - x[:, j]).min() < 1.5:
            continue
        carrier = np.zeros(40, dtype=int)
        ball = x[:, 0].copy()
        receiver = 4 if screen else 1
        for k, who in [(start + 8, receiver), (start + 17, 2)]:
            end = k + 5
            carrier[k + 1 : end] = -1
            carrier[end:] = who
            ball[k : end + 1] = np.linspace(ball[k], x[end, who], 6)
            ball[end:] = x[end:, who]
        if norm(np.diff(ball, axis=0)).max() > 14:
            continue
        x = np.concatenate([x, ball[:, None]], axis=1)
        if r.random() < 0.5:
            x[:, :, 1] = 50 - x[:, :, 1]
        if r.random() < 0.5:
            x[:, :, 0] = 94 - x[:, :, 0]
        off = r.permutation(5)
        de = r.permutation(5)
        inv = off.argsort()
        labels = np.array(marks)[:, de]
        return (
            x[:, np.r_[off, de + 5, 10]].astype("f"),
            np.where(carrier < 0, -1, inv[carrier]),
            np.where(labels < 0, 5, inv[labels]),
            attempt,
        )
    raise ValueError(seed)


W = Path(os.environ["W"])
families = [
    [
        (a, 1, c, d, e)
        for a in range(2)
        for c in range(2)
        for d in range(2)
        for e in styles
    ]
    for styles in [(0, 1, 2, 3, 4), (5,), (6,)]
]


def worker(pair):
    seed, config = pair
    return play(int(seed), config)


if __name__ == "__main__":
    import multiprocessing as mp

    tracks = set()
    stats = []
    with mp.get_context("spawn").Pool(4) as pool:
        for i, n in enumerate([6000, 1200, 1200]):
            seeds = np.arange(n) + 1100000 * (i + 1)
            configs = [families[i][j % len(families[i])] for j in range(n)]
            trials = pool.map(worker, zip(seeds, configs), chunksize=25)
            x, owner, marks, reject = map(np.stack, zip(*trials))
            assert np.array_equal(x[0], worker((seeds[0], configs[0]))[0])
            v = np.diff(x, axis=1) * 5
            assert (
                norm(v[:, :, :10]).max() < 18.01
                and norm(v[:, :, 10]).max() < 70.01
                and norm(np.diff(v[:, :, :10], axis=1) * 5).max() < 32.01
            )
            for tr in x.transpose(0, 2, 1, 3).reshape(-1, 40, 2):
                h = hashlib.sha256(tr.tobytes()).digest()
                assert h not in tracks
                tracks.add(h)
            np.savez(
                W / f"d{i}.npz",
                x=x,
                seeds=seeds,
                config=configs,
                owner=owner,
                marks=marks,
            )
            stats.append(
                dict(
                    n=n,
                    hash=hashlib.sha256(x.tobytes()).hexdigest(),
                    rejected=int(sum(reject)),
                    families=len(set(configs)),
                )
            )
            print(stats[-1], flush=True)
    assert len(set(sum(families, []))) == sum(map(len, families))
    Path("evidence/population.json").write_text(json.dumps(stats))
