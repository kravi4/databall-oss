"""Scoring only. Do not import this module from the prediction code."""

from compare32 import *


def assignment(a, uv):
    # common, greedy one-to-one correspondence under six-pixel tolerance
    dist = norm(a[..., None, 1:3] - uv[:, :, None])
    ok = (dist <= 6) & (a[..., 0, None] == slots // 5)
    winner = np.full(a.shape[:3], -1)
    used = np.zeros(uv.shape[:3], bool)
    priority = (
        np.where(ok, dist, 1e5).reshape(*a.shape[:2], -1).argsort(2, kind="stable")
    )
    r = np.arange(len(a))[:, None]
    j = np.arange(a.shape[1])
    for rank in range(int(ok.sum((2, 3)).max())):
        box = priority[:, :, rank] // 10
        name = priority[:, :, rank] % 10
        valid = ok[r, j, box, name] & ~used[r, j, name] & (winner[r, j, box] < 0)
        winner[r, j, box] = np.where(valid, name, winner[r, j, box])
        used[r, j, name] |= valid
    return winner


def audit(i):
    z = np.load(R / f"out{i}.npz")
    h, vis, uv = diagnostic(R, i)
    a = np.stack([np.load(R / f"p{j}.npz")["a"] for j in range(i, i + 30)])
    winner = assignment(a, uv)
    names = winner.clip(0)
    clear = np.take_along_axis(vis, names, 2)
    same = np.where(
        (slots[:, None] // 5 == slots[None, :] // 5)
        & (slots[:, None] != slots[None, :]),
        norm(uv[:, :, :, None] - uv[:, :, None]),
        np.inf,
    ).min(-1)
    overlap = np.take_along_axis(same, names, 2) < 20
    counts = []
    for prob in [a[..., 3:8], z["digit"][..., :5], z["post"]]:
        for group in [np.ones_like(clear), clear & ~overlap, ~clear | overlap]:
            valid = (winner >= 0) & group
            q = np.nan_to_num(prob[valid]).astype(float)
            c = q.argmax(-1) == winner[valid] % 5
            v = q.max(-1)
            q = (q + 1e-6) / (q.sum(1, keepdims=True) + 5e-6)
            entropy = -(q * np.log(q)).sum(1)
            t = (q.argsort(1)[:, -2:] == (winner[valid] % 5)[:, None]).any(1)
            counts.append(
                [len(c), c.sum(), t.sum(), entropy.sum(), ((v - c) ** 2).sum()]
            )
    result = {}
    for tag in ["OracleID", "OracleBoth", "OracleAll"]:
        x = old.observations(a, None, z["camF"], True)
        if tag == "OracleAll":
            x[:] = np.nan
            x[:, :, :10, 0] = np.where(vis, slots // 5, np.nan)
            x[:, :, :10, 1:3] = uv
            m = np.full_like(winner, -1)
            m[:, :, :10] = np.where(vis, slots, -1)
        else:
            m = winner
        if tag != "OracleID":
            x[..., 11:13] = inverse(h, x[..., 1:3])
        x[..., 3:8] = (m[..., None] >= 0) & (m[..., None] % 5 == np.arange(5))
        x[..., 13] = m >= 0
        ball = geo.project(z["camF"], a[:, :, :1, 14:16])[:, grid // 2, 0]
        result[tag] = recover(base_path(x), ball)
    np.savez(R / f"priv{i}", **result, stats=np.array(counts))
    print(i, flush=True)


if __name__ == "__main__":
    assert (R / "opened").exists()
    for i in range(0, 1200, 30):
        while not (R / f"out{i}.npz").exists():
            time.sleep(3)
        time.sleep(0.25)
        audit(i)
