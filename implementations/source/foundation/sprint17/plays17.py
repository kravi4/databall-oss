import sys

sys.path.insert(0, "../sprint16")
from predict16 import *

J = Path(os.environ["J"])
t.set_num_threads(1)


def plays(n, seed, change=False):
    r = t.arange(n)
    g = t.Generator().manual_seed(seed)
    u = t.rand(n, 60, generator=g)
    pos = (
        t.tensor([[60.0, 25], [69, 8], [69, 42], [81, 13], [81, 37]])[
            u[:, :5].argsort(1)
        ]
        + (u[:, 5:15].reshape(n, 5, 2) - 0.5) * 7
    )
    mark = u[:, 15:20].argsort(1)
    actor, buddy = u[:, 20:25].argsort(1)[:, :2].T
    a = t.stack([r % 5, (r // 5) % 3 + 5], 1)[t.randperm(n, generator=g)]
    if change:
        a[:, 0] = (a[:, 0] + 1) % 5
    b = 3 + (u[:, 25:27] * 18).long()
    c = b + 6 + (u[:, 27:29] * 11).long()
    G = (u[:, 29] * 3).long()
    rim = t.tensor([89.0, 25])
    A, B = mark.argsort(1)[r, actor], mark.argsort(1)[r, buddy]
    p = t.cat([pos, 0.8 * pos[r[:, None], mark] + 0.2 * rim], 1)
    z = []
    for k in range(40):
        active = (k >= b) & (k < c)
        carrier = t.where((a[:, 0] == 4) & (k >= b[:, 0]), actor, buddy)
        f = ((k - c[:, 0] + 2) / 4).clip(0, 1)[:, None]
        ball = (1 - f) * p[r, carrier] + f * p[r, actor]
        z.append(t.cat([p, ball[:, None]], 1))
        dest = pos.clone()
        dest += (rim - pos) * (0.16 * (G.float() - 1)[:, None, None] * np.sin(k / 13))
        targets = t.stack(
            [
                p[r, buddy] + t.tensor([2.0, -1]),
                rim.expand(n, -1),
                p[r, buddy],
                pos[r, actor] * t.tensor([1, -1]) + t.tensor([0, 50]),
                0.7 * rim + 0.3 * p[r, actor],
            ],
            1,
        )
        dest[r, actor] = t.where(
            active[:, 0, None], targets[r, a[:, 0]], dest[r, actor]
        )
        guard = 0.82 * p[r[:, None], mark] + 0.18 * rim
        swap = active[:, 1, None] & (a[:, 1, None] == 5)
        guard[r, A], guard[r, B] = t.where(swap, guard[r, B], guard[r, A]), t.where(
            swap, guard[r, A], guard[r, B]
        )
        guard[r, A] = t.where(
            active[:, 1, None] & (a[:, 1, None] == 6), ball, guard[r, A]
        )
        guard[r, B] = t.where(
            active[:, 1, None] & (a[:, 1, None] == 7), 0.5 * (ball + rim), guard[r, B]
        )
        delta = (t.cat([dest, guard], 1) - p) * (0.22 + 0.22 * u[:, 30:40, None])
        p = (
            (p + delta * (3.4 / delta.norm(dim=-1, keepdim=True).clamp_min(3.4)))
            .clamp_min(0)
            .minimum(t.tensor([94.0, 50.0]))
        )
    x = t.stack(z, 1)
    x[u[:, 42] < 0.5, :, :, 0] = 94 - x[u[:, 42] < 0.5, :, :, 0]
    j = t.randperm(n, generator=g) % 10
    return x, j, G, a, b, c, t.stack([actor, buddy, A + 5, B + 5], 1)


def prepare17(n, seed):
    x, j, G, a, b, c, actors = plays(n, seed)
    v = plays(n, seed, True)[0]
    pre = t.arange(40)[None] < b[:, 0, None]
    assert t.equal(x[pre], v[pre])
    assert t.equal(x, plays(n, seed)[0])
    assert (x >= 0).all() and (x <= t.tensor([94, 50])).all()
    assert (a[:, 0].bincount() == n // 5).all() and (
        a[:, 1].bincount()[5:] == n // 3
    ).all()
    np.savez(
        J / f"plays{seed}.npz",
        x=x,
        j=j,
        strategy=G,
        calls=a,
        start=b,
        end=c,
        participants=actors,
        alternative=v,
        outcome=(x[:, -1, 10] - x[t.arange(n), -1, actors[:, 0]]).norm(dim=-1),
    )
    return x, j, G, a, b, c, actors, v


if __name__ == "__main__":
    seen = set()
    for n, s in [(3000, 1701), (600, 1702)]:
        x, j, G, a, b, c, actors, v = prepare17(n, s)
        ids = {hashlib.sha256(p.numpy().tobytes()).hexdigest() for p in x}
        assert len(ids) == n and not ids & seen
        seen.update(ids)
        print(
            s,
            n,
            a.flatten().bincount().tolist(),
            (x[:, :, 5:10] - v[:, :, 5:10]).norm(dim=-1).mean().item(),
        )
