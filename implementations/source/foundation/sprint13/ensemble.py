from adapt import *
import arena, hashlib


def sample():
    with mp.get_context("spawn").Pool(4) as pool:
        rows = pool.map(
            arena.worker,
            [(8900000 + i, arena.families[2][i % 8] + (0,)) for i in range(1200)],
            chunksize=10,
        )
    x = np.stack([v[0] for v in rows])
    tracks = set()
    for a in [
        *[np.load(R / f"p{i}.npz")["x"] for i in range(5)],
        *[np.load(R / f"{k}.npy") for k in ["adapt", "repeat", "rotation"]],
        x,
    ]:
        for v in a.transpose(0, 2, 1, 3).reshape(-1, 40, 2):
            key = hashlib.sha256(v.tobytes()).digest()
            assert key not in tracks
            tracks.add(key)
    print(len(tracks), sum(v[3] for v in rows), flush=True)
    return (
        t.tensor(x),
        t.randperm(len(x), generator=t.Generator().manual_seed(8302)) % 10,
    )


def correction(a, u):
    d = u - a
    b = a + 0.65 * d * (3 / d.norm(dim=2, keepdim=True).clamp_min(3))
    return 0.25 * shift(b, -1) + 0.5 * b + 0.25 * shift(b, 1)


def snap(z, x, j):
    y = x.clone()
    y[t.arange(len(x)), :, j] = 1000
    ball = y[:, :, 10]
    free = (y[:, :, :5] - ball[:, :, None]).norm(dim=-1).amin(2) > 0.02
    curve = (shift(ball, 1) + shift(ball, -1) - 2 * ball).norm(dim=-1) > 0.005
    valid = (j[:, None] < 5) & free & curve & ((ball - z).norm(dim=-1) < 6)
    return t.where(valid[..., None], ball, z)


@t.no_grad()
def runfinal():
    x, j = sample()
    lib = t.cat([library(), bank(t.tensor(np.load(R / "adapt.npy")))])
    u = t.cat(
        [
            features(x[h], j[h], lib)[2] * features_g[:, None] + center
            for h in t.arange(len(x)).split(150)
            for features_g in [
                canonical(
                    x[h].masked_fill((j[h, None] == t.arange(11))[:, None, :, None], 0),
                    j[h, None] == t.arange(11),
                )[2]
            ]
        ]
    )

    def flip(v):
        return (v - center) * t.tensor([1.0, -1.0]) + center

    rows = []
    for s in seeds:
        net = Temporal()
        net.load_state_dict(t.load(R / f"adapt{s}.pt"))
        a, b = bench(x, j, W, s)
        z = net(*design(x, j))
        aug = 0.5 * (z + flip(net(*design(flip(x), j))))
        rows.append(dict(integrated=a, temporal=b, blend=correction(z, u), aug=aug))
    mean = {k: t.stack([row[k] for row in rows]).mean(0) for k in rows[0]}
    mean["smooth"] = correction(mean["aug"], u)
    mean["final"] = snap(mean["smooth"], x, j)
    assert t.equal(
        mean["final"],
        snap(
            mean["smooth"],
            x.masked_fill((j[:, None] == t.arange(11))[:, None, :, None], -123),
            j,
        ),
    )
    scores = {k: score(v, x, j) for k, v in mean.items()}
    np.savez(
        R / "last",
        x=x,
        j=j,
        **mean,
        **{k + str(s): row[k] for row, s in zip(rows, seeds) for k in row},
    )
    out = {k: agg(v[None]) for k, v in scores.items()}
    out["each"] = [
        {k: agg(score(v, x, j)[None]) for k, v in row.items()} for row in rows
    ]
    out["ci"] = {
        k: paired(scores["final"], scores[k])
        for k in ["temporal", "integrated", "blend"]
    }
    print(out)
    dump("ensemble", out)


if __name__ == "__main__":
    runfinal()
