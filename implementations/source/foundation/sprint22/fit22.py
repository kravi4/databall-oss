from scoring22 import score
import sys, hashlib, json, subprocess

sys.path.insert(0, "../sprint21")
import route21 as old
from paths22 import *
import torch as t

t.set_num_threads(2)


def load(f):
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def save(tag, v):
    Path("evidence/" + tag + ".json").write_text(
        json.dumps(v, indent=2, default=float, allow_nan=False)
    )


def batch(y, s, b=None, hist=None, lag=39, end=None, branch=True, team=True):
    def chunk(a):
        return None if a is None else a[i : i + 60]

    parts = []
    for i in range(0, len(s), 60):
        parts.append(
            predict(
                chunk(y), chunk(s), chunk(b), chunk(hist), lag, chunk(end), branch, team
            )
        )
    return tuple(np.concatenate(g) for g in zip(*parts))


def fit(X, a):
    x = t.tensor(X)
    truth = t.tensor(a)
    result = {}
    for arm in ["mse", "peak", "threshold", "full"]:
        ws = []
        for seed in [17, 27, 41]:
            t.manual_seed(seed)
            logits = t.randn(3, dtype=x.dtype, requires_grad=True)
            opt = t.optim.Adam([logits], lr=0.13)
            for _ in range(65):
                p = (x * logits.softmax(0)[None, :, None, None, None]).sum(1)
                e = t.linalg.vector_norm(p - truth, dim=-1).flatten(1)
                loss = e.square().mean()
                if arm in ("peak", "full"):
                    loss += t.logsumexp(2 * e, 1).mean() / 2
                if arm in ("threshold", "full"):
                    loss += 25 * t.sigmoid(2 * (e.amax(1) - 5)).mean()
                if arm == "full":
                    loss += 0.3 * e.topk(e.shape[1] // 10, 1).values.mean()
                    if a.shape[2] == 2:
                        loss += (
                            (
                                1
                                + e
                                - t.linalg.vector_norm(
                                    p - truth.flip(2), dim=-1
                                ).flatten(1)
                            )
                            .relu()
                            .mean()
                        )
                opt.zero_grad()
                loss.backward()
                opt.step()
            ws.append(logits.detach().softmax(0).tolist())
        result[arm] = ws
    return result


def blend(x, w):
    return np.einsum("nbtki,b->ntki", x, np.mean(w, 0))


def test(z):
    x = z["x"][:1000]
    s = z["ids"][:1000, :2]
    b = z["pre"][:1000]
    y = mask(x, s)
    ref = batch(y, s, b)[0]
    rng = np.random.default_rng(41)
    idx = np.c_[
        rng.random((1000, 5)).argsort(1),
        5 + rng.random((1000, 5)).argsort(1),
        np.full(1000, 10),
    ]
    inv = np.take_along_axis(idx.argsort(1), s, 1)
    alt = batch(take(y, idx), inv, take(b, idx))[0]
    drift = norm(ref - alt).max()
    print("drift", drift, flush=True)
    assert drift < 0.001
    assert np.array_equal(mask(x + 200 * (y == 0), s), y)
    for lag in (0, 5):
        a = y[:35].copy()
        a[:, 25:] += 20
        p = batch(y[:35], s[:35], b[:35], lag=lag)[0]
        q = batch(a, s[:35], b[:35], lag=lag)[0]
        assert np.array_equal(p[:, :, : 25 - lag], q[:, :, : 25 - lag])
    assert np.allclose(ref[:20], batch(y[:20], s[:20], b[:20])[0])
    return dict(drift=drift, count=1000, prefix=[0, 5], mask=True)


def dev():
    z = load(old.N / "I.npz")
    x = z["x"]
    b = z["pre"]
    audit = test(z)
    models = {}
    for k in (1, 2):
        s = z["ids"][:, :k]
        a = take(x, s)
        y = mask(x, s)
        X = batch(y, s, b if k == 2 else None)[0]
        models[str(k)] = fit(X[:900], a[:900])
        p = blend(X, models[str(k)]["full"])
        audit["I" + str(k)] = score(p[900:], a[900:], z["call"][900:])[1]
        audit["matched" + str(k)] = score(
            p[:120] if k == 2 else p,
            a[:120] if k == 2 else a,
            z["call"][:120] if k == 2 else z["call"],
        )[1]
        if k == 1:
            control = load(old.N / "Ipred.npz")
            for tag in ["old", "all"]:
                audit[tag] = score(control[tag][:, :, None], a, z["call"])[1]
        else:
            prev = load(old.N / "paths2-pre.npz")["paths"][:, 0]
            audit["pair"] = score(prev, a[:120], z["call"][:120])[1]
    assert (
        round(audit["old"]["strict"] * 100, 2) == 44.83
        and round(audit["all"]["rmse"], 3) == 5.048
        and round(audit["all"]["strict"] * 100, 2) == 38.42
        and round(audit["pair"]["named"] * 100, 2) == 84.44
    )
    save("audit", audit)
    save("weights", models)


if __name__ == "__main__" and sys.argv[1] == "dev":
    dev()
