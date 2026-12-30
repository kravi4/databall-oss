"""Development-only regression for the capacity operator. Do not rescore G."""

from model19 import *


def bound(k):
    return t.cat(
        [k[..., :5] / (k[..., :5].sum(2, True) / 1.35).clamp_min(1), k[..., 5:]], 3
    )


u = t.eye(6)[None, None, :5]
assert t.equal(bound(u), u)
u = t.ones(1, 1, 5, 6) / 6
assert t.equal(bound(u), u)
v = t.zeros_like(u)
v[..., 1] = 1
assert abs(float(bound(v).sum()) - 1.35) < 1e-5
x, j, c, _, edge = fixture(300, 1991)
edge[:, :, 2][c == 1] = 5
z = observed(x, j, 0)[0]
z[t.arange(len(z)), :, j] = estimate(z, j, ["all"])["all"]
delta = z[:, :, 5:10, None] - z[:, :, None, :5]
cost = dist(delta) + dist(delta.diff(dim=1, prepend=delta[:, :1]))
out = {}
for corrected in (False, True):
    k = t.cat([(-cost / 2).exp(), t.full_like(cost[..., :1], 0.018)], 3)
    for _ in range(8):
        k = k / k.sum(3, True)
        k = (
            bound(k)
            if corrected
            else t.cat(
                [k[..., :5] / k[..., :5].sum(2, True).clamp_min(1.35), k[..., 5:]], 3
            )
        )
    p = k / k.sum(3, True)
    out[str(corrected)] = [
        float((p.argmax(3) == edge).float().mean()),
        float((p.argmax(3) == 5).float().mean()),
        float((p - F.one_hot(edge, 6)).square().sum(3).mean()),
    ]
save("capacity", out)
print(out)
