from fit22 import *


def defense(p, edge):
    # compare frozen and geometry-adjusted null/team posteriors
    def metrics(u):
        pred = u.argmax(-1)
        ok = pred == edge
        changes = np.diff(edge, axis=1) != 0
        alarm = np.diff(pred, axis=1) != 0
        near = np.stack(
            [np.pad(alarm, ((0, 0), (2, 2), (0, 0)))[:, i : i + 39] for i in range(5)]
        ).any(0)
        return dict(
            correct=ok.mean(),
            precision=ok[pred != 5].mean(),
            recall=((pred != 5) & ok).sum() / (edge != 5).sum(),
            nullPrecision=((pred == 5) & ok).sum() / max(1, (pred == 5).sum()),
            nullRecall=ok[edge == 5].mean() if (edge == 5).any() else 0,
            brier=((u - np.eye(6)[edge]) ** 2).sum(-1).mean(),
            timing=near[changes].mean(),
            alarms=alarm.sum(),
            changes=changes.sum(),
        )

    return metrics(p)


def run(z, full):
    weights = json.loads(Path("evidence/weights.json").read_text())
    x, b, h, c = [z[i] for i in ("x", "pre", "hist", "call")]
    out = {}
    rows = {}
    paths = {}
    for k in [1, 2]:
        s = z["ids"][:, :k]
        a = take(x, s)
        y = mask(x, s)
        w = weights[str(k)]

        def record(tag, p, choices=None):
            key = str(k) + tag
            paths[key] = p
            rows[key], m = score(p, a, c)
            if k == 2:
                m["idf"] = old.metrics_id(t.tensor(p), t.tensor(a))[1]
            if choices is not None:
                hits = (norm(choices - a[:, None]) <= 5).mean((2, 3))
                m.update(
                    oracle=hits.max(1).mean(),
                    regret=(hits.max(1) - hits[:, 0]).mean(),
                    completeOracle=(hits.max(1) == 1).mean(),
                )
                if full:
                    np.save(O / (key + ".npy"), choices)
            out[key] = m

        if k == 1:
            yt = t.tensor(y)
            j = t.tensor(s[:, 0])
            abc = old.frozen(yt, j)
            prev, P, A, _ = old.route(yt, j, abc)
            record("19", abc[1].numpy()[:, :, None])
            record("21", prev["all"].numpy()[:, :, None])
            U = P.numpy()
            out["frozenDefense"] = defense(U, z["edge"])
            # infer responsibilities using reconstructed trajectory below
        else:
            for tag, pre, hist in [
                ("21", b, None),
                ("21cold", None, None),
                ("21game", b, h),
            ]:
                p = old.propose(
                    t.tensor(y),
                    t.tensor(s),
                    None if pre is None else t.tensor(pre),
                    None if hist is None else t.tensor(hist),
                )[0].numpy()
                record(tag, p[:, 0], p if tag == "21" else None)
        base = b if k == 2 else None
        X, C, Q = batch(y, s, base)
        for tag, v in w.items():
            record(tag, blend(X, v))
        record("branch", C[:, 0], C)
        record(
            "selected8",
            blend(X, w["full"]),
            np.concatenate([blend(X, w["full"])[:, None], C[:, :7]], 1),
        )
        if full:
            np.save(O / f"post{k}.npy", Q)
        if k == 1:
            fill = y.copy()
            fill[np.arange(len(x)), :, s[:, 0]] = paths["1full"][:, :, 0]
            D = norm(fill[:, :, 5:10, None] - fill[:, :, None, :5])
            v = np.concatenate([-D / 2, np.full(D.shape[:-1] + (1,), -4.5)], -1)
            # team rotation probability controls persistence
            rot = A.softmax(2).numpy()[:, :, 3, None, None]
            V = np.exp(v) * np.maximum(U, 0.001) ** 0.42
            V /= V.sum(-1, keepdims=True)
            for i in range(1, 40):
                V[:, i] += 0.38 * (1 - rot[:, i]) * (V[:, i - 1] - V[:, i])
            out["defense"] = defense(V, z["edge"])
            if full:
                np.save(O / "responsibility.npy", V)
            continue
        swap = b.copy()
        swap[np.arange(len(s))[:, None], :, s] = b[
            np.arange(len(s))[:, None], :, s[:, ::-1]
        ]
        for tag, past, hist, lag, br, tm in [
            ("cold", None, None, 39, 1, 1),
            ("prior", None, h, 39, 1, 1),
            ("game", b, h, 39, 1, 1),
            ("wrong", None, np.roll(h, 1, 0), 39, 1, 1),
            ("swap", swap, None, 39, 1, 1),
            ("causal", b, None, 0, 1, 1),
            ("lag", b, None, 5, 1, 1),
            ("return", b, None, 39, 1, 1),
            ("static", b, None, 39, 0, 1),
            ("local", b, None, 39, 1, 0),
            ("simple", None, None, 0, 0, 0),
            ("B", b, None, 0, 0, 0),
            ("BC", b, None, 0, 1, 0),
            ("C", None, None, 0, 1, 0),
            ("D", None, None, 0, 0, 1),
            ("E", None, None, 39, 0, 0),
        ]:
            feat = batch(
                y, s, past, hist, lag, z.get("end") if tag == "return" else None, br, tm
            )[0]
            record(tag, blend(feat, w["full"]))
            if tag in ["simple", "B", "BC", "causal", "C", "D", "E"]:
                record(tag + "Mean", feat[:, 0])
        record("mean", X[:, 0])
        record("corrupt", blend(batch(y, s, b, np.roll(h, 1, 0))[0], w["full"]))
        record("prior3", blend(batch(y, s, None, h[:, -3:])[0], w["full"]))
        record("game3", blend(batch(y, s, b, h[:, -3:])[0], w["full"]))
        record("hold", np.repeat(take(b, s)[:, -1:], 40, 1))
        print("finished", len(out), flush=True)
    rng = np.random.default_rng(41)
    ix = rng.integers(len(c), size=(5000, len(c)))
    for key, idx in [("2named", 1), ("2strict", 2), ("1strict", 2)]:
        delta = (rows[key[0] + "full"] - rows[key[0] + "21"])[:, idx]
        out[key] = [
            delta.mean(),
            *np.quantile(delta[ix].mean(1), [0.0125, 0.9875]),
            delta.std() / np.sqrt(len(delta)) * 3.08,
        ]
    if full:
        np.savez(O / "pred.npz", **paths)
        np.savez(O / "rows.npz", **rows)
        save("results", out)
    else:
        print(out["2full"])


if __name__ == "__main__":
    full = sys.argv[1] == "final"
    if full:
        for name in ["design", "lock"]:
            subprocess.run(
                ["shasum", "-a", "256", "-c", "evidence/" + name + ".sha256"],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        f = O / "J.npz"
        assert (
            hashlib.sha256(f.read_bytes()).hexdigest()
            == json.loads(Path("evidence/seal.json").read_text())["sha"]
        )
        (O / "opened").touch(exist_ok=False)
        run(load(f), True)
    else:
        run({k: v[:60] for k, v in load(old.N / "I.npz").items()}, False)
