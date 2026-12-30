from metrics24 import *
from recover24 import *
import sys

sys.path.insert(0, "../sprint23")
from infer23 import (
    Path,
    Q,
    os,
    json,
    hashlib,
    subprocess,
    load,
    save,
    take,
    mask,
    base,
    models,
    old,
    t,
    infer,
)

Z = Path(os.environ["Z"])


def expand(x):
    a = x.repeat(2, axis=1)
    a[:, 1:-1:2] = (x[:, 1:] + x[:, :-1]) / 2
    return a


def evaluate(z, full):
    n = len(z["x"])
    r = np.arange(n)[:, None]
    s = z["ids"][:, :2]
    a = take(z["x"], s).astype(float)
    b = z["pre"]
    h = z["hist"]
    y = mask(z["x"], s)
    initial = take(z["initial"][:, None], s)[:, 0].astype(float)
    rot = z["call"] == 3
    out = {}
    records = {}
    cases = {}
    masks = {}
    common = np.broadcast_to(ticks % 5 != 0, (n, 80))

    def add(key, p, times=None):
        hidden = np.ones((n, 80), bool)
        if times is not None:
            hidden[r, times - 1] = False
        assert np.isfinite(p).all()
        cases[key] = p.astype("f")
        masks[key] = hidden
        v = rows(p, a, hidden)
        w = rows(p, a, common & hidden)
        records[key] = np.stack([v, w])
        out[key] = dict(
            hidden=stats(v, rot).tolist(),
            common=stats(w, rot).tolist(),
            odd=stats(rows(p, a, hidden & (ticks % 2 == 1)), rot).tolist(),
            count=int(v[:, 2].sum()),
            points=int(v[:, 0].sum()),
            rot=int(v[rot, 2].sum()),
        )

    ms = models()
    odd = y[:, ::2]
    st = base(odd, s, b, branch=False)
    dy = base(odd, s, b)
    p23, act, u, _ = infer(ms, odd, s, b, h, st, dy)
    st, dy = expand(st), expand(dy)
    p23 = expand(p23["full"])
    p22 = expand(base(odd, s, b, h))
    p21 = expand(
        old.propose(t.tensor(odd), t.tensor(s), t.tensor(b), t.tensor(h))[0][
            :, 0
        ].numpy()
    )
    for key, p in [
        ("XXI", p21),
        ("XXII", p22),
        ("XXIII", p23),
        ("static", st),
        ("dynamic", dy),
    ]:
        add(key, p)
    link = oracle(y, s, z["edge"], p23)
    add("links", link)
    inferred = oracle(y, s, expand(u[:, :, :, :]).argmax(-1), p23)
    add("estimated", inferred)
    ev = z["event"]
    actors = np.take_along_axis(z["actor"], s[:, None], axis=2)
    for mode in [
        "class",
        "time",
        "actor",
        "timed",
        "joint",
        "shift",
        "wrong",
        "missing",
    ]:
        e = events(st, dy, ev, actors, mode)
        add(mode, e)
        if mode == "joint":
            joint = e
    for j in range(8):
        event = np.zeros_like(ev)
        event[:, :, j] = ev[:, :, j]
        add("only" + str(j), events(st, dy, event, actors, "time"))
        add("drop" + str(j), events(st, dy, ev & ~event, actors, "timed"))
    hybrid = np.where(ev.any(2)[:, :, None, None], link, joint)
    add("both", hybrid)
    print("oracles", flush=True)
    rng = np.random.default_rng(17)
    risk = np.linalg.norm(st - dy, axis=-1).mean(2).reshape(n, 16, 5).mean(2)
    risk = np.minimum(risk / 8, 1.0)
    tactical = expand(1 - act[:, :, 0]).reshape(n, 16, 5).mean(2)
    prior = np.broadcast_to(initial[:, None], a.shape)
    add("initial", prior)
    add("last", np.broadcast_to(a[:, -1:], a.shape), np.full((n, 1), 80))
    for m in range(1, 17):
        times = uniform(n, m)
        fix = a[r, times - 1]
        add("u" + str(m), bridge(initial, times, fix), times)
        for tag, v in [
            ("risk", risk),
            ("event", tactical),
            ("random", rng.random((n, 16))),
        ]:
            tt = (
                schedule(m, v)
                if tag != "random"
                else np.c_[
                    np.sort(v[:, :15].argsort(1)[:, : m - 1] + 1, 1), np.full(n, 16)
                ]
                * 5
            )
            assert (np.diff(tt, axis=1) > 0).all()
            add(tag + str(m), bridge(initial, tt, a[r, tt - 1]), tt)
        for tag, lag in [("live", 0), ("lag", 5)]:
            add(tag + str(m), bridge(initial, times, fix, lag), times)
        noisy = fix + np.random.default_rng(27 + m).normal(0, 1, fix.shape)
        corrupted = np.where(
            np.random.default_rng(41 + m).random((n, m, 1, 1)) < 0.1,
            fix[:, :, ::-1],
            fix,
        )
        for tag, f in [
            ("noise", noisy),
            ("swap", corrupted),
            ("repair", reassociate(initial, corrupted)),
        ]:
            add(tag + str(m), bridge(initial, times, f), times)
        for tag, p in [("guided", p23), ("perfect", hybrid)]:
            err = fix - p[r, times - 1]
            add(tag + str(m), p + bridge(initial - p[:, 0], times, err), times)
        print("anchors", m, flush=True)
    vis = np.take_along_axis(z["visible"], s[:, None], axis=2).all(2)
    # camera-only target pair sightings, exclude fully visible queries
    seen = vis & (ticks % 5 == 0)
    times = np.where(seen, ticks, 0)
    lo = np.maximum.accumulate(times, 1)
    hi = np.minimum.accumulate(np.where(seen, ticks, 81)[:, ::-1], 1)[:, ::-1]
    hi = np.where(hi == 81, lo, hi)
    f = np.concatenate([initial[:, None], a], 1)
    w = ((ticks - lo) / (hi - lo).clip(1))[..., None, None]
    cam = f[r, lo] * (1 - w) + f[r, hi] * w
    add("camera", cam)
    masks["camera"] = ~seen
    v = rows(cam, a, ~seen)
    records["camera"][0] = v
    out["camera"].update(
        hidden=stats(v, rot).tolist(),
        count=int(v[:, 2].sum()),
        points=int(v[:, 0].sum()),
        rot=int(v[rot, 2].sum()),
        fixes=seen.sum(1).mean(),
        none=int((~seen.any(1)).sum()),
    )
    if full:
        np.savez(Z / "rows.npz", **records)
        np.savez(Z / "pred.npz", **cases)
        np.savez(Z / "hidden.npz", **masks)
        save("results", out)
    else:
        print(out["XXIII"], out["u8"])


if __name__ == "__main__":
    if sys.argv[1] == "final":
        for item in ["design", "lock"]:
            subprocess.run(
                ["shasum", "-a", "256", "-c", "evidence/" + item + ".sha256"],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        f = Z / "L.npz"
        assert (
            hashlib.sha256(f.read_bytes()).hexdigest()
            == json.loads(Path("evidence/seal.json").read_text())["sha"]
        )
        (Z / "opened").touch(exist_ok=False)
        evaluate(load(f), True)
    else:
        z = load(Q / "K.npz")
        for k in z:
            z[k] = z[k][:60]
        z.update(
            initial=z["pre"][:, -1],
            event=np.eye(8, dtype=bool)[expand(z["event"])],
            actor=np.ones((60, 80, 10), bool),
            visible=np.ones((60, 80, 10), bool),
            edge=z["edge"].repeat(2, axis=1),
            x=z["x"].repeat(2, axis=1),
        )
        evaluate(z, False)
