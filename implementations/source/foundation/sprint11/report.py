from eval11 import *


def summarize(d):
    a = d.mean((0, 1), dtype=np.float64)
    a[0] = np.sqrt(a[0])
    return a.tolist()


def compare(s, k):
    a = s["ABCDEF"].mean(0)
    b = s[k].mean(0)
    rng = np.random.default_rng(411)
    draw = []
    for _ in range(100):
        j = rng.integers(len(a), size=(100, len(a)))
        draw.append(
            np.stack(
                [
                    np.sqrt(a[j, 0].mean(1)) - np.sqrt(b[j, 0].mean(1)),
                    (a[j, 4] - b[j, 4]).mean(1),
                ],
                1,
            )
        )
    return np.quantile(np.concatenate(draw), [0.025, 0.975], axis=0).tolist()


def stats():
    runs = [
        json.loads(s) for s in Path("evidence/history.jsonl").read_text().splitlines()
    ]
    assert len(runs) == 60 and all(len(r["steps"]) == 120 for r in runs)
    result = dict(flagged=sum(r["collapse"] for r in runs))
    x, j = read(1)
    y, m = view(x, j, "0")
    a, q, _ = features(y, m, anchor(y, m), j)
    result["rank"] = []
    for seed in seeds:
        net = load("ABCDEF", seed)
        z = net(a, q)[-1]
        result["rank"].append(diagnostics(z.flatten(0, 1)))
    v = np.load(W / "scores1_0.npz")
    best = min(
        [
            "linear",
            "anchor",
            "filter",
            "smooth",
            "CV",
            "hold",
            "supervised",
            "refit",
            "base",
        ],
        key=lambda k: summarize(v[k])[0],
    )
    result["control"] = best
    for mode in ["legacy", "0", "2", "5", "10", "20", "mixed", "future"]:
        s = np.load(
            W / ("scores10_legacy.npz" if mode == "legacy" else f"scores2_{mode}.npz")
        )
        result[mode] = {k: summarize(s[k]) for k in s.files}
        result[mode]["paired"] = compare(s, "frozen")
        result[mode]["perseed"] = [summarize(a[None]) for a in s["ABCDEF"]]
        if mode == "0":
            result["best_delta"] = compare(s, best)
    if True:
        tr = np.load(old / "2.npz")
        m = np.isnan(tr["observed"][0, ..., 0]).all(1)
        for k in ["frozen", "ABCDEF"]:
            result[k + "legacyAbsent"] = float(
                np.sqrt(
                    np.mean(
                        [
                            ((np.load(W / f"10_legacy_{k}_{seed}.npy") - tr["x"]) ** 2)
                            .sum(-1)
                            .transpose(0, 2, 1)[m]
                            .mean()
                            for seed in seeds
                        ]
                    )
                )
            )
    val = np.load(W / "prob1.npz")["stats"]
    test = np.load(W / "prob2.npz")["stats"]
    tau = np.quantile(val[:, :, 1], 0.9, axis=1, method="higher")
    result["prob"] = dict(
        nll=test[:, :, 0].mean().item(),
        threshold=tau.tolist(),
        coverage=float((test[:, :, 1] <= tau[:, None]).mean()),
        width=float((2 * test[:, :, 2] * tau[:, None]).mean()),
        oracle=float(np.sqrt(test[:, :, 3].mean())),
        top=float(np.sqrt(test[:, :, 4].mean())),
        diversity=float(test[:, :, 5].mean()),
    )
    dump("summary", result)


if __name__ == "__main__":
    stats()
