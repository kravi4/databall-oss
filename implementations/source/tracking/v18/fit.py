"""Learn regularized displacement from non-benchmark Game Pulse games."""

import os, json, gzip, numpy as np, time, csv
from pathlib import Path


def train():
    D = Path(os.environ["D"])
    held = {c["game"] for c in json.load(open("inputs/manifest.json"))}
    summary = []
    total = np.zeros((7, 5, 5))
    for g in ["0042500303"] + ["004250031" + str(i) for i in range(1, 8)]:
        assert g not in held
        r = json.load(gzip.open(D / (g + ".traj.gz")))
        S = np.zeros_like(total)
        for i in range(2, len(r) - 6, 4):
            q, t, w, a = r[i]
            b = r[i - 1][3]
            c = r[i - 2][3]
            if (
                q != r[i - 2][0]
                or abs(t + 400 - r[i - 2][1]) > 100
                or abs(w - r[i - 2][2] - 400) > 100
            ):
                continue
            for n in a.keys() & b.keys() & c.keys():
                v = [a[n][j] - b[n][j] for j in (0, 1)]
                if sum(d * d for d in v) > 25:
                    continue
                mates = [
                    k for k in a.keys() & b.keys() if k != n and a[k][2] == a[n][2]
                ]
                if len(mates) < 2:
                    continue
                for j in (0, 1):
                    x = [
                        v[j],
                        b[n][j] - c[n][j],
                        sum(a[k][j] - b[k][j] for k in mates) / len(mates),
                        1.0,
                    ]
                    for h in range(1, 7):
                        Q, T, W, A = r[i + h]
                        if (
                            Q != q
                            or abs(t - T - h * 200) > 110
                            or abs(W - w - h * 200) > 110
                            or n not in A
                        ):
                            break
                        y = A[n][j] - a[n][j]
                        if abs(y) > 5 * h:
                            break
                        S[h] += np.outer(x + [y], x + [y])
        summary.append(dict(game=g, frames=len(r), examples=int(S[:, 3, 3].sum())))
        total += S
        print(summary[-1], flush=True)
    np.save("expansion/statistics.npy", total)
    with open("expansion/training.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=summary[0])
        w.writeheader()
        w.writerows(summary)


def coefficients():
    return {
        h: np.linalg.solve(s[:4, :4] + 10 * np.eye(4), s[:4, 4])
        for h, s in enumerate(np.load("expansion/statistics.npy"))
        if h
    }


if __name__ == "__main__":
    train()
    print(coefficients())
