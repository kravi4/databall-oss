"""Post-lock development audit of the effective lookahead of the two-stage smoother."""

from route20 import *

x, j, *_ = fixture(32, 7201)
y = observed(x, j, 0)[0]


def forecast(y, a, b):
    return reconstruct(y, j, *classify(y, j, a), b)


out = {}
for name, a, b in [("causal", 0, 0), ("locked", 5, 5), ("five", 0, 5)]:
    p = forecast(y, a, b)
    d = 0.0
    short = 0.0
    for cut in [14, 22, 31]:
        z = x.clone()
        z[:, cut:] = t.rand_like(z[:, cut:]) * t.tensor([94, 50])
        diff = dist(p - forecast(observed(z, j, 0)[0], a, b))
        d = max(d, float(diff[:, : cut - a - b].max()))
        short = max(short, float(diff[:, : cut - 5].max()))
    assert d < 0.0001
    out[name] = [a + b, d, short]
assert out["locked"][2] > 0.001
save("prefix", out)
print(out)
