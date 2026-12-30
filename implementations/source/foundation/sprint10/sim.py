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
    trans, screen, switch, cut = config
    for attempt in range(100):
        home = np.array(
            [[57, 25], [68, 6], [68, 44], [80, 12], [72, 31]], float
        ) + r.uniform(-3, 3, (5, 2))
        a = home - [38 * trans, 0]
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
            assign = np.arange(5)
            if switch and u >= 7:
                assign[[0, 4]] = [4, 0]
            marks.append(assign)
            opp = p[assign] + v[assign] * 0.5 + cap(np.array([89, 25]) - p[assign], 3.5)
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


def mask(x, seed, forecast):
    r = np.random.default_rng(seed + 70000)
    if forecast:
        m = np.zeros((40, 11), bool)
        m[30:] = True
    else:
        m = r.random((40, 11)) < 0.03
        # scripted pan, screen-space proximity proxy, full track and block dropout
        pan = 47 + r.uniform(-7, 7) + 12 * np.sin(np.arange(40) * 0.12)
        m |= abs(x[:, :, 0] - pan[:, None]) > 36
        m[:, :10] |= (norm(x[:, :10, None] - x[:, None, :10])[..., 0] < 2.7).sum(2) > 1
        m[:, r.integers(10)] = True
        m[12:23, r.integers(10)] = True
    return m


def observe(x, m, forecast):
    y = np.where(m[..., None], np.nan, x)
    if not forecast:
        y[16:20, [1, 2]] = y[16:20, [2, 1]]
        y[24:29, 3] = y[23:28, 3].copy()
        y[m] = np.nan
    return y


def generate():
    hashes = set()
    groups = set()
    stats = {}
    for split, (n, configs) in enumerate(zip([192, 32, 64], sets)):
        assert not groups.intersection(configs)
        groups.update(configs)
        seeds = np.arange(n) + 10000 * (split + 1)
        cases = [play(int(s), configs[i % len(configs)]) for i, s in enumerate(seeds)]
        x, owner, marks, reject = map(np.stack, zip(*cases))
        v = np.diff(x, axis=1) * 5
        a = np.diff(v, axis=1) * 5
        assert norm(v[:, :, :10]).max() < 18.001 and norm(a[:, :, :10]).max() < 32.001
        assert norm(v[:, :, 10]).max() < 70.001
        for i, s in enumerate(seeds):
            assert np.array_equal(x[i], play(int(s), configs[i % len(configs)])[0])
            for track in x[i].transpose(1, 0, 2):
                h = hashlib.sha256(track.tobytes()).hexdigest()
                assert h not in hashes
                hashes.add(h)
        ys = []
        for f in (False, True):
            obs = []
            for z, s in zip(x, seeds):
                m = mask(z, s, f)
                o = observe(z, m, f)
                alt = z.copy()
                alt[m] += 500
                assert np.array_equal(o, observe(alt, m, f), equal_nan=True)
                obs.append(o)
            ys.append(obs)
        np.savez_compressed(
            O / f"{split}.npz",
            x=x,
            velocity=v,
            acceleration=a,
            team=[0] * 5 + [1] * 5 + [-1],
            carrier=owner,
            flight=owner < 0,
            assignment=marks,
            seeds=seeds,
            config=[configs[i % len(configs)] for i in range(n)],
            observed=ys,
        )
        stats[split] = dict(
            n=n,
            rejections=int(sum(reject)),
            hidden=np.isnan(np.array(ys)[..., 0]).sum((1, 2, 3)).tolist(),
            coordinates=hashlib.sha256(x.tobytes()).hexdigest(),
        )
        print(split, stats[split], flush=True)
    Path("evidence/simulation.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    generate()
