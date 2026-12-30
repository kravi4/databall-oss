from pilot import *


def metric(p, x, m):
    e = np.linalg.norm(p - x, axis=-1)
    assert np.isfinite(e).all()
    hit = e <= 5
    final = np.where(m, np.arange(40)[:, None], -1).max(0)
    v = np.linalg.norm(np.diff(p, axis=0), axis=-1) * 5
    bad = (p < 0).any(-1) | (p > [94, 50]).any(-1)
    bad[1:] |= v > np.array([18.001] * 10 + [70.001])
    keep = m.any(0)
    return [
        np.mean(e[m] ** 2),
        e[m].mean(),
        e[final[keep], np.where(keep)[0]].mean(),
        hit[m].mean(),
        hit[m].all(),
        (hit | ~m).all(0)[keep].mean(),
        bad[m].mean(),
        np.quantile(e[m], 0.95),
    ]


def report(c):
    a = c.mean((0, 1))
    a[0] = np.sqrt(a[0])
    return dict(
        zip("rmse ade fde hit continuity track violation p95".split(), a.tolist())
    )


def evaluate(i, f, choice=None):
    z = np.load(O / f"{i}.npz")
    x = z["x"]
    y = z["observed"][f]
    m = np.isnan(y[..., 0])
    start = time.perf_counter()
    base = [controls(w, f) for w in y]
    times = dict(controls=time.perf_counter() - start)
    preds = {
        k: np.array([[np.where(a[..., None], d[k], b) for a, d, b in zip(m, base, y)]])
        for k in base[0]
    }
    obs = t.tensor(np.nan_to_num(y))
    mask = t.tensor(m)
    b = t.tensor(np.stack(list(map(anchor, y))))
    for k in ["JEPA", "supervised", "noPhysics"]:
        pred = []
        times[k] = 0.0
        for s in seeds:
            net = Net().eval()
            net.load_state_dict(t.load(O / f"{k}{s}.pt")["model"])
            with t.no_grad():
                start = time.perf_counter()
                pred.append(net(obs, mask, b)[0].numpy())
                times[k] += time.perf_counter() - start
        preds[k] = np.stack(pred)
    cases = {
        k: np.array(
            [[metric(a, b, c) for a, b, c in zip(trial, x, m)] for trial in arr]
        )
        for k, arr in preds.items()
    }
    scores = {k: report(c) for k, c in cases.items()}
    if not choice:
        choice = min(
            (k for k in scores if k not in ("JEPA", "noPhysics")),
            key=lambda k: scores[k]["rmse"],
        )
    np.savez_compressed(O / f"pred{i}{f}.npz", **preds)
    np.savez_compressed(O / f"cases{i}{f}.npz", **cases)
    ids = np.random.default_rng(99).integers(len(x), size=(10000, len(x)))

    def boot(k):
        c = cases[k].mean(0)[ids].mean(1)
        return np.stack([np.sqrt(c[:, 0]), c[:, 4]], 1)

    delta = boot("JEPA") - boot(choice)
    return dict(
        control=choice,
        metrics=scores,
        seconds=times,
        interval=np.quantile(delta, [0.025, 0.975], axis=0).tolist(),
        by_seed=[report(a[None]) for a in cases["JEPA"]],
        by_scenario={
            k: [report(c[:, j::2]) for j in range(2)] for k, c in cases.items()
        },
    )


if __name__ == "__main__":
    val = [evaluate(1, f) for f in range(2)]
    test = [evaluate(2, f, val[f]["control"]) for f in range(2)]
    Path("evidence/results.json").write_text(
        json.dumps(dict(validation=val, test=test), indent=2)
    )
    for a in test:
        print(a["control"], a["interval"])
        for k, v in a["metrics"].items():
            print(k, *[round(u, 4) for u in v.values()])
