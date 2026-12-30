import sys, os

sys.path.insert(0, "../sprint12")
from follow import *
from results import agg, paired

R = Path(os.environ["R"])


def panel(i):
    a = np.load(R / f"p{i}.npz")
    x = t.tensor(a["x"])
    j = t.randperm(len(x), generator=t.Generator().manual_seed(5910 + i)) % 10
    return x, j, t.tensor(a["state"]).float()


def temporal(s, path=W):
    net = Temporal()
    net.load_state_dict(t.load(path / f"supp{s}.pt"))
    return net.eval()


@t.no_grad()
def bench(x, j, path, seed):
    y, m = view(x, j, "0")
    a = Assign()
    a.load_state_dict(t.load(path / "assign17.pt"))
    net = Joint(full)
    net.load_state_dict(t.load(path / f"{full}{seed}.pt")["net"])
    mu, _, w, *_ = net(make(y, m, j, a))
    return (mu * w.softmax(1)[:, None, :, None]).sum(2), temporal(seed, path)(
        *design(y, j)
    )


def score(q, x, j):
    p = x.clone()
    p[t.arange(len(x)), :, j] = q
    return stats(p, x, view(x, j, "0")[1])


if __name__ == "__main__":
    out = {}
    for i in range(2):
        if i == 0:
            x, j = read(2)
        else:
            a = np.load(W / "fresh.npz")
            x, j = map(t.tensor, (a["x"], a["j"]))
        vals = []
        for s in seeds:
            q = bench(x, j, W, s)[i]
            p = t.tensor(
                np.load(W / (f"p_zero_{s}.npy" if not i else f"supptemporal{s}.npy"))
            )
            if p.ndim == 4:
                p = at(p, j)
            assert t.allclose(q, p, atol=0.001)
            vals.append(score(q, x, j))
        out[str(i)] = v = agg(np.stack(vals))
        print(i, v, flush=True)
        assert (
            abs(v[0] - [5.686, 3.597][i]) < 0.001
            and abs(v[4] - [0.0253, 0.1561][i]) < 0.0001
        )
    Path("evidence/replay.json").write_text(json.dumps(out))
