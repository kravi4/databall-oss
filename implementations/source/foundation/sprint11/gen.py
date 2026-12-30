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
            assign = np.arange(5)
            if switch and u >= 7:
                assign[[0, 4]] = [4, 0]
            if style == 3 and switch and u >= 11:
                assign[[1, 3]] = assign[[3, 1]]
            marks.append(assign)
            opp = p[assign] + v[assign] * 0.5 + cap(np.array([89, 25]) - p[assign], 3.5)
            if style == 1:
                opp[4] = 0.6 * opp[4] + 0.4 * np.array([83, 25])
            if style == 2 and 5 <= u <= 10:
                opp[4] = p[0] + [3, 3]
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
        return x.astype("f"), carrier, np.array(marks), attempt
    raise ValueError(seed)


W = Path(os.environ["W"])
families = [
    [
        (a, b, c, d, e)
        for a in (0, 1)
        for b, c in ((0, 0), (1, 0), (1, 1))
        for d in (0, 1)
        for e in (0, 1, 2)
        if not (c and e == 2)
    ],
    [(a, 1, 1, d, 2) for a in (0, 1) for d in (0, 1)],
    [(a, 1, 1, d, 3) for a in (0, 1) for d in (0, 1)],
]


def worker(pair):
    seed, config = pair
    return play(int(seed), config)


if __name__ == "__main__":
    import multiprocessing as mp

    tracks = set()
    stats = []
    with mp.get_context("spawn").Pool(4) as pool:
        for i, n in enumerate([5000, 1000, 1000]):
            seeds = np.arange(n) + 100000 * (i + 1)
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
