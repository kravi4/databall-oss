from common import *


def agg(rows):
    a = rows.mean((0, 1), dtype=float)
    a[0] = a[0] ** 0.5
    return a.tolist()


def get(n):
    return np.load(W / f"cases{n}.npz")


def paired(a, b):
    rng = np.random.default_rng(411)
    out = []
    for _ in range(100):
        j = rng.integers(len(a), size=(100, len(a)))
        out.append(
            np.stack(
                [
                    (a[j, 0].mean(1) ** 0.5 - b[j, 0].mean(1) ** 0.5),
                    (a[j, 4] - b[j, 4]).mean(1),
                ],
                1,
            )
        )
    return np.quantile(np.concatenate(out), [0.025, 0.975], axis=0).tolist()


def decide():
    routes = {}
    for n in ["zero", "forecast"]:
        z = get("val" + n)
        routes[n] = min(
            ["new", "anchor", "hold", "ten", "eleven", "priorD"],
            key=lambda k: agg(z[k])[0],
        )
    val = np.load(W / "probvalzero.npz")
    tau = np.quantile(val["prob"][:, :, 0], 0.9, axis=1, method="higher")
    return dict(routes=routes, tau=tau.tolist(), rank=val["diag"].tolist())


if __name__ == "__main__":
    plan = decide()
    if "--lock" in sys.argv:
        dump("routing", plan)
        print(plan)
        raise SystemExit
    assert plan == json.loads(Path("evidence/routing.json").read_text())
    fits = [json.loads(l) for l in Path("evidence/fits.jsonl").read_text().splitlines()]
    assert len(set((r["name"], r["seed"]) for r in fits)) == len(fits) == 63
    assert all(len(r["steps"]) == 96 for r in fits)
    out = {}
    for n in [
        "valzero",
        "valforecast",
        "legacy",
        "prior",
        "zero",
        "forecast",
        "remap",
        "bridge",
        "double",
        "delay",
    ]:
        z = get(n)
        assert all(np.isfinite(z[k]).all() for k in z.files)
        out[n] = {k: agg(z[k]) for k in z.files}
        out[n]["by_seed"] = [agg(v[None]) for v in z["new"]]
        out[n]["intervals"] = {
            k: paired(z["new"].mean(0), z[k].mean(0))
            for k in (["ten", "eleven", "priorD"] if n == "zero" else ["ten"])
        }
        out[n]["any"] = int(z["new"][:, :, 4].any(0).sum())
        out[n]["every"] = int(z["new"][:, :, 4].all(0).sum())
        print(
            n,
            "new",
            np.round(out[n]["new"], 4),
            "controls",
            [
                (k, round(out[n][k][0], 3), round(out[n][k][4], 4))
                for k in ["ten", "eleven", "priorD", "anchor"]
            ],
        )
    test = np.load(W / "probzero.npz")["prob"]
    tau = np.array(plan["tau"])[:, None]
    out["calibration"] = dict(
        coverage=float((test[:, :, 0] <= tau).mean()),
        width=float((2 * test[:, :, 1] * tau).mean()),
        energy=float(test[:, :, 2].mean()),
        oracle=float(test[:, :, 3].mean() ** 0.5),
        top=float(test[:, :, 4].mean() ** 0.5),
    )
    out["max_remap"] = max(
        float(
            np.abs(
                np.roll(np.load(W / f"p_zero_{s}.npy")[:, :, 5:10], 1, 2)
                - np.load(W / f"p_remap_{s}.npy")[:, :, 5:10]
            ).max()
        )
        for s in seeds
    )
    out["rankflags"] = sum(v["diag"][1] < 2 for v in fits)
    dump("results", out)
