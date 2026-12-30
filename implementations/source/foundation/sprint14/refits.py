from frozen import *


def read14(name):
    x = t.tensor(np.load(T / f"{name}.npy"))
    j = (
        t.randperm(
            len(x), generator=t.Generator().manual_seed(107 + sum(map(ord, name)))
        )
        % 10
    )
    return (x[:, -1], j, x[:, :-1]) if x.ndim == 5 else (x, j, None)


def prepare(x, j):
    return list(
        map(t.cat, zip(*[design(x[h], j[h]) for h in t.arange(len(x)).split(200)]))
    ), at(x, j)


def model(s):
    net = Temporal()
    net.load_state_dict(t.load(R / f"adapt{s}.pt"))
    return net


if __name__ == "__main__":
    x, j, _ = read14("fit")
    ys, jj, h = read14("trainB")
    parts = [prepare(x, (j + i) % 10) for i in (0, 3, 6)]
    other = [prepare(ys, (jj + i) % 10) for i in (0, 3, 6)]
    for s in seeds:
        t.manual_seed(s)
        net = model(s)
        for stage, items in [("refit", parts), ("adapted", other)]:
            opt = t.optim.AdamW(net.parameters(), lr=0.0015)
            for i in range(3):
                ds, y = items[i]
                for k in t.randperm(len(y)).split(128):
                    v = net(*[u[k] for u in ds])
                    err = (v - y[k]).norm(dim=2)
                    loss = (
                        err.square().mean()
                        + 2 * err.topk(4).values.mean()
                        + 3 * t.sigmoid((err.amax(1) - 5) / 0.5).mean()
                    )
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        net.parameters(), 1, error_if_nonfinite=True
                    )
                    opt.step()
            t.save(net.state_dict(), T / f"{stage}{s}.pt")
            print(s, stage, loss.detach().item(), flush=True)
