"""Controlled experiment on held-out optical game. Reuse frozen network and change endpoint reliability."""

from links import *
from run19 import params, W
import os


def stress():
    r = json.load(gzip.open(os.environ["D"] + "/0042500317.traj.gz"))
    out = []
    rng = np.random.default_rng(199)
    for n in (2, 6, 11, 16, 26, 51, 76, 121):
        x = []
        for i in range(2, len(r) - n - 2):
            j = i + n
            h = i + n // 2
            if (
                r[i - 2][0] != r[j + 2][0]
                or abs(r[i][1] - r[j][1] - 200 * n) > 300
                or abs(r[j][2] - r[i][2] - 200 * n) > 300
                or not r[i - 2][1] > r[i][1] > r[h][1] > r[j][1] > r[j + 2][1]
            ):
                continue
            ids = sorted(
                set.intersection(*(set(r[k][3]) for k in [i - 2, i, h, j, j + 2]))
            )
            if len(ids) < 2:
                continue
            name = ids[rng.integers(len(ids))]
            other = [s for s in ids if s != name and r[j][3][name][2] == r[j][3][s][2]]
            if not other:
                continue
            wrong = min(
                other, key=lambda s: math.dist(r[j][3][name][:2], r[j][3][s][:2])
            )
            x.append(
                [
                    *(r[k][3][name][:2] for k in [i - 2, i, h, j, j + 2]),
                    *(r[k][3][wrong][:2] for k in [j, j + 2]),
                ]
            )
        for sigma, swap in [(0.8, False), (3, False), (0.8, True)]:
            a, b, y, c, d, c2, d2 = np.array(x).transpose(1, 0, 2)
            if swap:
                c, d = c2, d2
            a, b, c, d = np.array([a, b, c, d]) + rng.normal(0, sigma, (4, len(b), 2))
            dt = n * 0.2
            u = (n // 2) / n
            z = np.c_[
                b / [94, 50],
                (c - b) / (dt * 10),
                (b - a) / 4,
                (d - c) / 4,
                np.full(len(b), dt / 10),
                np.full(len(b), u),
                np.zeros((len(b), 4)),
            ]
            for k in (0, 2, 4):
                z = z @ params[k].T + params[k + 1]
                if k < 4:
                    z = z / (1 + np.exp(-z))
            p = b + (c - b) * u
            rad = W["q"] * np.exp(z[:, 2].clip(-2, 4))
            for m, hyp in [
                ("linear", p),
                ("network_no_neighbors", p + 4 * u * (1 - u) * dt * z[:, :2]),
            ]:
                e = np.linalg.norm(hyp - y, axis=1)
                out.append(
                    dict(
                        mask=n - 1,
                        sigma=sigma,
                        swap=int(swap),
                        method=m,
                        n=len(b),
                        hit=np.mean(e <= 5),
                        mae=e.mean(),
                        coverage=np.mean(e <= rad) if m != "linear" else "",
                    )
                )
    dump("stress", out)


if __name__ == "__main__":
    stress()
