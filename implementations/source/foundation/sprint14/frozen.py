import sys

sys.path.insert(0, "../sprint13")
from ensemble import *
from functools import lru_cache

T = Path(os.environ["T"])


@lru_cache(None)
def libs():
    l = library()
    return l, t.cat([l, bank(t.tensor(np.load(R / "adapt.npy")))])


def geometric(x, j, l):
    return list(
        map(t.cat, zip(*[features(x[h], j[h], l) for h in t.arange(len(x)).split(125)]))
    )


def flip(v):
    return (v - center) * t.tensor([1.0, -1.0]) + center


@t.no_grad()
def frozen(x, j):
    a, b = libs()
    f, o, p, std, g, l, *_ = geometric(x, j, a)
    u = geometric(x, j, b)[2] * g[:, None] + center
    raw = []
    aug = []
    for s in seeds:
        net = Temporal()
        net.load_state_dict(t.load(R / f"adapt{s}.pt"))
        cp = t.load(R / f"plushead{s}.pt")

        def apply(model, x):
            return t.cat(
                [model(*design(x[h], j[h])) for h in t.arange(len(x)).split(240)]
            )

        d = (
            f,
            o,
            p,
            std,
            g,
            l,
            (apply(temporal(s), x) - center) * g[:, None],
            None,
            None,
        )
        raw.append(
            head(d, design13(d, cp[True])[0], six, cp[six])[0] * g[:, None] + center
        )
        aug.append(0.5 * (apply(net, x) + flip(apply(net, flip(x)))))
    z = correction(t.stack(aug).mean(0), u)
    return t.stack(raw), z, snap(z, x, j), u


if __name__ == "__main__":
    x, j, _ = panel(3)
    raw = frozen(x, j)[0]
    for seed, q in zip(seeds, raw):
        assert np.allclose(q, np.load(R / f"pred3-{seed}.npz")[six], atol=0.001)
    out = {"integrated": agg(np.stack([score(p, x, j) for p in raw]))}
    z = np.load(R / "last.npz")
    x, j = t.tensor(z["x"]), t.tensor(z["j"])
    for k, q in zip(["smooth", "final"], frozen(x, j)[1:3]):
        assert np.allclose(q, z[k], atol=0.001)
        out[k] = agg(score(q, x, j)[None])
    for a, (b, c) in zip(
        out.values(), [(4.277, 0.305), (2.938, 0.4167), (2.861, 0.4308)]
    ):
        assert abs(a[0] - b) < 0.001 and abs(a[4] - c) < 0.0001
    print(out)
    dump("replay", out)
