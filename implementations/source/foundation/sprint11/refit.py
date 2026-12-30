from inputs import *

x, j = read(0)
y, m = view(x, j, "train")
b = anchor(y, m, train=True)
history = []
for s in seeds:
    t.manual_seed(s)
    net = Net()
    teacher = copy.deepcopy(net.encoder).requires_grad_(False)
    opt = t.optim.AdamW(net.parameters(), lr=0.0003)
    start = time.monotonic()
    for idx in t.randperm(len(x)).split(32):
        w = m[idx]
        q = x[idx]
        pred, z = net(y[idx], w, b[idx])
        target = teacher(q, t.zeros_like(w))
        f = nn.functional.normalize
        l = (f(z[w]) - f(target[w])).abs().mean()
        v = pred.diff(dim=1) * 5
        loss = (
            0.5 * l
            + ((pred - q)[w] / 10).square().mean()
            + 0.1 * ((v - q.diff(dim=1) * 5)[w[:, 1:] | w[:, :-1]] / 20).abs().mean()
            + 0.1
            * (
                (t.relu(v[:, :, :10].norm(dim=-1) - 18) / 18).mean()
                + ((t.relu(-pred) + t.relu(pred - t.tensor([94, 50]))) / 20).mean()
            )
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        with t.no_grad():
            for a, c in zip(teacher.parameters(), net.encoder.parameters()):
                a.lerp_(c, 0.01)
    t.save(
        dict(model=net.state_dict(), teacher=teacher.state_dict()), W / f"refit{s}.pt"
    )
    history.append([s, time.monotonic() - start])
    print(history[-1], flush=True)
    dump("refits", history)
