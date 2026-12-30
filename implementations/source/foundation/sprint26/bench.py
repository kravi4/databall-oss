import sys, time, subprocess, json, hashlib

sys.path[:0] = ["../sprint25", "../sprint24"]
from track import *
from learn import Net, t, features
from metrics24 import rows, stats
import model25 as old
from pathlib import Path
from sim26 import sha
from vision25 import detect, records
from pixels import read

seeds = [17, 27, 41]


def pair(x, s):
    return np.take_along_axis(x, s[:, None, :, None], 2)


def replay():
    m = np.load(old.D / "M.npz")
    truth = pair(m["x"], m["ids"][:, :2])
    b = m["initial"][:, :10]
    x, c, _ = old.track(np.load(old.D / "pixels.npy"), b)
    p = pair(old.recover(b, x, c, 80, True), m["ids"][:, :2])
    v = rows(p, truth, np.tile(np.arange(1, 81) % 5 != 0, (len(b), 1)))
    assert np.allclose(v, np.load(old.D / "rows.npz")["full"])
    print("M matched", stats(v, m["call"] == 3), flush=True)


def loadnets(dev):
    nets = []
    for seed in seeds[:1] if dev else seeds:
        model = Net()
        model.load_state_dict(t.load(D / f"net{seed}.pt", weights_only=True))
        nets.append(model.eval())
    return nets


@t.inference_mode()
def decode(x, ts, nets, lag=500, shuffle=False):
    z, g = fill(x, ts, grid, lag)
    if not nets:
        return z[:, :, :10], None
    y = z.copy()
    if shuffle:
        y[:, :, 5:10] = np.roll(y[:, :, 5:10], 1, axis=0)
    f = t.from_numpy(features(y, g))
    out = []
    for part in f.split(48):
        draws = []
        for model in nets:
            d, s, u = model(part)
            draws.append(t.cat([d, s[..., None] ** 2 + u**2], -1))
        out.append(t.stack(draws).mean(0).numpy())
    a = np.concatenate(out)
    return np.clip(z[:, :, :10] + a[..., :2], [0, 0], [94, 50]), a[..., 2:]


def diagnostic(x, ts, b, truth, s, c):
    seen = np.isfinite(x[:, :, 0:10, 0])
    v = pair(x, s)
    ok = np.isfinite(v[..., 0])
    t0 = np.maximum.accumulate(ok * ts[None, :, None], 1)
    gap = (
        np.diff(np.concatenate([t0, np.full_like(t0[:, :1], 400)], 1), axis=1).max(1)
        / 50
    )
    back = ok[:, 1:] & ~ok[:, :-1]
    latency = ((ts[None, 1:, None] - t0[:, :-1]) / 50)[back]
    near = norm(v[:, :, :, None] - truth[:, ts, None, :10])
    who = near.argmin(-1)
    correct = (who == s[:, None]) & (near.min(-1) < 2)
    swaps = (who[:, 1:] != who[:, :-1]) & ok[:, 1:] & ok[:, :-1]
    return dict(
        freq=ok[:, 1:].sum(1).mean() / 8,
        gaps=np.percentile(gap, [50, 95, 100]).tolist(),
        switches=int(swaps.sum()),
        fragments=int(back.sum()),
        latency=float(latency.mean()) if latency.size else 0,
        correct=correct[:, 1:][ok[:, 1:]].mean(),
        missing=int((~ok[:, 1:]).all(2).sum()),
    )


def frozen(n, b):
    raw = np.full((n, 18, 14, 13), np.nan, "f")
    for i in range(n):
        for j, (tm, data) in enumerate(zip(times, read(i))):
            if tm % 25:
                continue
            a = detect(data)
            if len(a):
                raw[i, 1 + tm // 25, : len(a)] = a[:14]
    x, c, _ = old.track(raw, b[:, :10])
    p = old.recover(b[:, :10], x, c, 80, True)
    return fill(np.concatenate([b[:, None, :10], p], 1), np.arange(81) * 5, grid)[0]


def controls():
    replay()
    z = np.load(old.D / "M.npz")
    b = z["initial"][:24]
    o = np.load(old.D / "pixels.npy")[:24, 1:]
    o = np.pad(o, [(0, 0), (0, 0), (0, 0), (0, 5)], constant_values=np.nan)
    o = o[:, np.arange(201) // 13]
    for kind in ["deadline", "learned", "random", "uniform"]:
        keep = schedule(o, kind, 40, 17)
        assert np.array_equal(
            keep, schedule(np.where(keep[..., None, None], o, np.nan), kind, 40, 17)
        )
    ts = np.arange(201) * 2
    a = o.copy()
    a[:, 101:] = np.nan
    x, c = track(o, b, ts)
    xx, _ = track(a, b, ts)
    for lag in [0, 25]:
        assert np.array_equal(
            decode(x, ts, [], lag)[0][:, grid + lag <= 200],
            decode(xx, ts, [], lag)[0][:, grid + lag <= 200],
        )
    y = refine(x, ts, 3)
    p, var = decode(y, ts, loadnets(True))
    assert np.isfinite(p).all() and (var > 0).all()
    truth = z["x"][:24]
    aux = np.concatenate([b[:, None], np.repeat(truth, 5, axis=1)], 1)
    diagnostic(x, ts, b, aux, z["ids"][:24, :2], c)

    def censor(v):
        v = v.copy()
        v[:, 1::2] = np.nan
        return features(*fill(v, np.arange(401), grid))

    check = censor(aux)
    aux[:, 1::2] += 800
    assert np.array_equal(check, censor(aux))
    print(
        "budget isolation, future exclusion, hidden perturbation, finite variance passed"
    )


if __name__ == "__main__" and sys.argv[1] == "check":
    controls()
