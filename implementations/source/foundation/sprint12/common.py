import sys, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sprint11"))
from eval11 import *
import eval11, inputs

prev = W.parent / "foundation11"
eval11.W = prev


def earlier(k, s):
    if k == "ten":
        return eval11.load("frozen", s)
    return eval11.load("ABCDEF" if k == "eleven" else "D", s)


def oldpred(net, y, m, b):
    if isinstance(net, Net):
        return t.cat([net(y[h], m[h], b[h])[0] for h in t.arange(len(y)).split(64)])
    p = y.clone()
    r, j = t.where(m.any(1))
    for group in t.arange(len(y)).split(96):
        rows = (r >= group[0]) & (r <= group[-1])
        i = r[rows]
        a = j[rows]
        f, q, w = features(y[i], m[i], b[i], a)
        mu, _, _, l, _ = net(f, q)
        wt = (
            t.zeros(len(y), 3).index_add_(0, i, l)
            / t.bincount(i, minlength=len(y)).clamp_min(1)[:, None]
        )
        p[i, :, a] = t.where(
            w[..., None], (mu * wt[i].softmax(-1)[:, None, :, None]).sum(2), q
        )
    return p


def data(name):
    if name == "legacy":
        z = np.load(old / "2.npz")
        x = t.tensor(z["x"])
        y = t.tensor(z["observed"][0])
        m = y.isnan()[..., 0]
        return x, y.nan_to_num(), m, m[:, :, :10].all(1).long().argmax(1)
    if name == "prior":
        inputs.W = prev
        x, j = inputs.read(2)
        inputs.W = W
        return x, *view(x, j, "0"), j
    i = 1 if name.startswith("val") else 2
    x, j = read(i)
    mode = name.removeprefix("val")
    y, m = view(x, j, "future" if mode == "forecast" else "0")
    if mode == "double":
        m[t.arange(len(x)), 8:32, (j + 5) % 10] = True
        y = x.masked_fill(m[..., None], 0)
    if mode == "delay":
        y[:, 2:, 5:10] = y[:, :-2, 5:10].clone()
    if mode == "remap":
        y[:, :, 5:10] = y[:, :, 5:10].roll(1, 2)
        x[:, :, 5:10] = x[:, :, 5:10].roll(1, 2)
        m[:, :, 5:10] = m[:, :, 5:10].roll(1, 2)
        j = t.where(j >= 5, (j - 5 + 1) % 5 + 5, j)
    if mode == "bridge":
        m = t.zeros_like(m)
        m[t.arange(len(x)), 8:32, j] = True
        y = x.masked_fill(m[..., None], 0)
    return x, y, m, j


@t.no_grad()
def replay():
    out = {}
    for n in ["legacy", "prior"]:
        x, y, m, j = data(n)
        b = anchor(y, m)
        for k in ["ten", "eleven", "D"]:
            scores = []
            absent = []
            for s in seeds:
                p = oldpred(earlier(k, s), y, m, b)
                scores.append(metrics(p, x, m))
                absent.append((at(p - x, j) ** 2).sum(-1).mean().item())
                if n == "legacy" and k == "ten":
                    assert np.allclose(
                        p,
                        np.load(old / "pred20.npz")["JEPA"][seeds.index(s)],
                        atol=1e-4,
                    )
            mean = np.mean(scores, (0, 1))
            out[n + k] = [
                np.sqrt(np.mean(absent)),
                float(np.sqrt(mean[0])),
                float(mean[4]),
            ]
    for key, exp in [
        ("legacyten", 17.55747),
        ("priorten", 14.54295),
        ("prioreleven", 11.71426),
        ("priorD", 9.67046),
    ]:
        assert abs(out[key][0] - exp) < 0.001, (key, out)
    assert abs(out["legacyten"][1] - 10.47095) < 0.001
    dump("replay", out)
    print(out)


if __name__ == "__main__":
    replay()
