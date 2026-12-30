from forecast17 import *
import subprocess


@t.no_grad()
def evaluate(x, j, h, name, labels0=None):
    start = time.monotonic()
    y, m = observed(x, j, 0)
    preds, paths, out, p = infer(y, j)
    if name in ["E", "smoke"]:
        old, X, _ = ingredients(x, j, None)
        preds["old15"] = route15(old, X, groups, t.load(U / "policy.pt")[0])
        q, _ = components(y, j, old["A"])
        preds["prior"] = mix(q, full, t.load(V / "policy.pt")[0])
        preds["random"] = old["A"]
        preds["signature"] = batch(y, j, h)["E"].mean(0)
        preds["past16"] = predict(y, j, h)[0]
    else:
        with np.load(V / f"{name}pred.npz") as data:
            for dst, src in [
                ("prior", full),
                ("old15", "prior"),
                ("random", "random"),
                ("signature", "signature"),
                ("past16", "past3"),
            ]:
                if src in data:
                    preds[dst] = t.tensor(data[src])
    if h is not None:
        preds["context"] = project(0.6 * preds["signature"] + 0.4 * preds[full], y, j)
    elapsed = time.monotonic() - start
    assert all(t.isfinite(v).all() for v in preds.values())
    scores = {k: score(v, x, j) for k, v in preds.items()}
    main = scores[full]
    err = (preds[full] - at(x, j)).norm(dim=-1)
    assert np.array_equal(main[:, 4], (err.amax(1) <= 5).numpy())
    radius = json.loads(Path("evidence/audit.json").read_text())["radius"]
    info = dict(
        n=len(j),
        metrics={k: agg(v[None]) for k, v in scores.items()},
        paired={
            k: paired(main, scores[k]) for k in ["prior", "old15", "random", "base"]
        },
        seconds=elapsed,
        strict=int(main[:, 4].sum()),
        radius=radius,
        coverage=(err.amax(1) <= radius).float().mean(),
        sides=[agg(main[idx.numpy()][None]) for idx in [j < 5, j >= 5]],
        dist=uncertainty(paths, at(x, j)),
    )
    if labels0 is not None:
        info["actions"] = tactical(out, *labels0)
    if name in ["E", "smoke", "original", "transfer"]:
        info["joint"] = multi(x, j, h)
    save(name, info)
    np.savez(J / f"{name}pred.npz", **preds)
    np.savez(J / f"{name}rows.npz", **scores)
    np.savez_compressed(
        J / f"{name}distribution.npz",
        paths=paths,
        game=out[0],
        attack=out[1],
        defense=out[2],
        clock=out[3],
    )
    ids = t.tensor([0, err.amax(1).argmax()])

    def scene(k):
        v = x[ids].clone()
        v[t.arange(2), :, j[ids]] = preds[k][ids]
        return v

    np.savez(
        J / f"vis{name}.npz",
        x=x[ids],
        old=scene("prior"),
        new=scene(full),
        obs=y[ids].masked_fill(m[ids, :, :, None], t.nan),
        indices=ids,
    )
    print(name, info["metrics"][full], elapsed, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        x, j, h = read14("valB")
        _, _, _, a, b, c, _ = source17(1702)
        evaluate(x[:24], j[:24], h[:24], "smoke", (a[:24], b[:24], c[:24]))
    elif mode == "source":
        for name in ["original", "transfer", "zone", "hard", "follow"]:
            evaluate(*read14(name), name)
    elif mode == "final":
        subprocess.run(
            ["shasum", "-a", "256", "-c", "evidence/lock.sha256"],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        seal = json.loads(Path("evidence/seal.json").read_text())
        file = J / "E.npz"
        assert hashlib.sha256(file.read_bytes()).hexdigest() == seal["sha"]
        (J / "opened").touch(exist_ok=False)
        with np.load(file) as f:
            x, j, h, a, b, c = [t.tensor(f[k]) for k in ("x", "j", "h", "a", "b", "c")]
        assert j.tolist() == seal["mask"]
        evaluate(x, j, h, "E", (a, b, c))
