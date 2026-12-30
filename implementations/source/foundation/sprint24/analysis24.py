import numpy as np, os, json
from pathlib import Path
from metrics24 import *

Z = Path(os.environ["Z"])
ev = Path("evidence")
r = np.load(Z / "rows.npz")
z = np.load(Z / "L.npz")
pred = np.load(Z / "pred.npz")
h = np.load(Z / "hidden.npz")
a = z["x"][np.arange(1200)[:, None], :, z["ids"][:, :2]].transpose(0, 2, 1, 3)
rot = z["call"] == 3
res = json.loads((ev / "results.json").read_text())
for tag in pred.files:
    mask = h[tag]
    x = pred[tag]
    assert np.array_equal(rows(x, a, mask)[:, 2], r[tag][0, :, 2])
    assert (mask[:, ticks % 5 != 0]).all()
    assert np.allclose(stats(r[tag][0], rot), res[tag]["hidden"])
print(len(pred.files), "verified", flush=True)
rng = np.random.default_rng(41)
W = rng.multinomial(1200, np.full(1200, 1 / 1200), size=5000).astype(float)


def calc(t):
    s = W @ t
    return np.stack(
        [
            s[:, 2] / 1200,
            s[:, 1] / s[:, 0],
            np.sqrt(s[:, 3] / s[:, 0]),
            W @ (t[:, 2] * rot) / (W @ rot),
            s[:, 4] / s[:, 0],
        ],
        1,
    )


def slack(x):
    return np.min(
        (np.asarray(x) - [0.65, 0.9, 2.5, 0.5, 0.9]) * [1, 1, -0.4, 1, 1], axis=-1
    )


out = dict(
    nrot=int(rot.sum()),
    panels=len(pred.files),
    schedules={},
    bounds={},
    intervals={},
    contrasts={},
)
for mode in [
    "u",
    "noise",
    "swap",
    "repair",
    "event",
    "risk",
    "random",
    "live",
    "lag",
    "guided",
    "perfect",
]:
    passed = [m for m in range(1, 17) if slack(res[mode + str(m)]["hidden"]) > 0]
    out["schedules"][mode] = passed
for m in range(1, 17):
    tag = "u" + str(m)
    mat = calc(r[tag][0])
    out["bounds"][tag] = np.quantile(slack(mat), 0.05 / 16)
    out["intervals"][tag] = np.quantile(mat, [0.025, 0.975], axis=0).tolist()
for k, b in (
    [("links", "estimated"), ("joint", "static"), ("both", "XXIII"), ("XXIII", "XXII")]
    + [
        (f"{m}{i}", f"u{i}")
        for i in [2, 4, 6, 7, 8, 16]
        for m in ["event", "risk", "noise", "repair", "random", "lag", "guided"]
    ]
    + [(f"u{i}", "XXIII") for i in range(1, 17)]
):
    diff = r[k][1, :, 2] - r[b][1, :, 2]
    out["contrasts"][k + "-" + b] = [
        diff.mean(),
        *np.quantile(W @ diff / 1200, [0.025, 0.975]),
    ]
# Gaussian residual model with independent axes and Brownian bridges. Fit diffusion on K first differences.
k = np.load(Path(os.environ["Q"]) / "K.npz")["x"][:, :, :10].astype(float)
D = (np.diff(k, axis=1) ** 2).mean() / 0.2
info = {}
for m in [1, 2, 4, 8, 16]:
    step = 80 // m
    idx = ticks % step
    var = D * 0.1 * idx * (step - idx) / step
    v = var[ticks % 5 != 0]
    E = (pred["u" + str(m)] - a)[:, ticks % 5 != 0]
    # 128 conditional bridge simulations on first 24 rosters, independently repeated per anchor interval
    noise = rng.normal(size=(128, 24, m, step, 2, 2)) * np.sqrt(0.1 * D)
    noise = noise.cumsum(3)
    noise -= (
        noise[:, :, :, -1:]
        * np.arange(1, step + 1)[None, None, None, :, None, None]
        / step
    )
    mc = noise.reshape(128, 24, 80, 2, 2)[:, :, ticks % 5 != 0]
    info[m] = dict(
        var=v.mean(),
        samplevar=mc.var(0, ddof=1).mean(),
        bits=0.5 * np.log2(2 * np.pi * np.e * v).mean(),
        coverage=(np.sum(E**2, -1) <= -2 * np.log(0.1) * v[:, None]).mean(),
        empirical=(E**2).mean(),
    )
# A balanced hidden detour left or right, identical endpoint, teammates and game state.
arc = 6 * np.sin(np.pi * np.arange(81) / 80) ** 2
pair = np.stack([25 + arc, 25 - arc])
assert np.allclose(pair[0, [0, -1]], pair[1, [0, -1]]) and np.ptp(pair[:, 40]) > 10
draw = rng.integers(2, size=10000)
freq = draw.mean()
out.update(
    diffusion=D,
    posterior=info,
    twins=dict(
        bits=-freq * np.log2(freq) - (1 - freq) * np.log2(1 - freq),
        variance=pair[draw, 40].var(),
        separation=np.ptp(pair[:, 40]),
    ),
)
(ev / "analysis.json").write_text(json.dumps(out, indent=2))
print(out["schedules"], out["bounds"])
