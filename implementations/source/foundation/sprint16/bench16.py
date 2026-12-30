from predict16 import *
import subprocess


@t.no_grad()
def evaluate(x, j, h, name, roles=None):
    start = time.monotonic()
    y, m = observed(x, j, 0)
    if name in ["D", "smoke"]:
        old, X, _ = ingredients(x, j, None)
        baseline = route15(old, X, groups, t.load(U / "policy.pt")[0])
        anchor = old["A"]
        phys = old["D"]
        sig = batch(y, j, h[:, -3:])["E"].mean(0)
    else:
        with np.load(U / f"{name}pred.npz") as data:
            baseline, anchor, phys = [
                t.tensor(data[k]) for k in ["ABCDEF", "A", "physical"]
            ]
            sig = t.tensor(data["signature"]) if h is not None else None
    q, (a, d, z) = components(y, j, anchor)
    pol, radius = t.load(V / "policy.pt")
    preds = {k: mix(q, k, pol) for k in arms}
    preds.update(prior=baseline, random=anchor, physical=phys, fixed=matrix(q).mean(2))
    for key in "BCDE":
        preds["direct" + key] = q[key]
    if h is not None:
        preds["signature"] = sig
        for length in [1, 3, 5, 10]:
            if length <= h.shape[1]:
                preds[f"past{length}"] = predict(y, j, h[:, -length:])[0]
        preds["scrambled"] = predict(
            y, j, h[:, :, t.tensor([2, 3, 4, 0, 1, 6, 7, 8, 9, 5, 10])]
        )[0]
    elapsed = time.monotonic() - start
    assert all(t.isfinite(v).all() for v in preds.values())
    scores = {k: score(v, x, j) for k, v in preds.items()}
    main = scores[full]
    err = (preds[full] - at(x, j)).norm(dim=-1)
    assert np.array_equal(main[:, 4], (err.amax(1) <= 5).numpy())
    raw = mix(q, full, (pol[0], t.inf))
    fallback = (raw - anchor).norm(dim=-1).mean(1) > pol[1]
    risks = t.stack([loss(q[k], at(x, j)) for k in q])
    cost = loss(preds[full], at(x, j))
    off = j < 5
    out = dict(
        n=len(j),
        metrics={k: agg(v[None]) for k, v in scores.items()},
        paired={
            k: paired(main, scores[k]) for k in ["prior", "random", "physical", "fixed"]
        },
        seconds=elapsed,
        strict=int(main[:, 4].sum()),
        radius=radius,
        coverage=(err.amax(1) <= radius).float().mean(),
        fallback=fallback.float().mean(),
        regret=(cost - risks.amin(0)).mean(),
        worse=(cost > risks[-1]).float().mean(),
        sides=[agg(main[idx.numpy()][None]) for idx in [off, ~off]],
        destination=(d[off] - at(x, j)[off, -1]).norm(dim=-1).mean(),
    )
    if roles is not None:
        truth = roles.argsort(1)[t.arange(len(j)), j % 5][off]
        code = a[off].argmax(1)
        out.update(
            intent=(truth == code).float().mean(),
            confusion=t.bincount(5 * truth + code, minlength=25).reshape(5, 5),
        )
    if name in ["D", "smoke", "original", "transfer"]:
        out["joint"] = multi(x, j, h)
    save(name, out)
    np.savez(V / f"{name}pred.npz", **preds)
    np.savez(V / f"{name}rows.npz", **scores)
    ids = t.tensor([0, err.amax(1).argmax()])

    def scene(k):
        v = x[ids].clone()
        v[t.arange(2), :, j[ids]] = preds[k][ids]
        return v

    np.savez(
        V / f"vis{name}.npz",
        x=x[ids],
        old=scene("prior"),
        new=scene(full),
        obs=y[ids].masked_fill(m[ids, :, :, None], t.nan),
        indices=ids,
    )
    print(name, out["metrics"][full], elapsed, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        x, j, h = read14("valB")
        evaluate(
            x[:18],
            j[:18],
            h[:18].repeat(1, 4, 1, 1, 1)[:, :10],
            "smoke",
            t.arange(5).expand(18, -1),
        )
    elif mode == "source":
        for n in ["original", "transfer", "hard", "zone", "follow"]:
            evaluate(*read14(n), n)
    elif mode == "final":
        subprocess.run(
            ["shasum", "-a", "256", "-c", "evidence/lock.sha256"],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        seal = json.loads(Path("evidence/seal.json").read_text())
        file = V / "D.npz"
        assert hashlib.sha256(file.read_bytes()).hexdigest() == seal["sha"]
        (V / "opened").touch(exist_ok=False)
        with np.load(file) as f:
            x, j, h, roles = [t.tensor(f[k]) for k in ("x", "j", "h", "roles")]
        assert j.tolist() == seal["mask"]
        evaluate(x, j, h, "D", roles)
