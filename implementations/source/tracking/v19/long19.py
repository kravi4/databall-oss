from links import *
import os

rows = json.load(gzip.open(os.environ["D"] + "/0042500317.traj.gz"))
rng = np.random.default_rng(191)
out = []
for k in [1, 3, 5, 10, 15, 25, 50, 75, 120]:
    a = []
    for i in range(0, len(rows) - k - 1):
        j = i + k + 1
        h = (i + j) // 2
        if (
            rows[i][1] <= rows[h][1]
            or rows[h][1] <= rows[j][1]
            or rows[i][0] != rows[j][0]
            or abs(rows[i][1] - rows[j][1] - 200 * (k + 1)) > 500
            or abs(rows[j][2] - rows[i][2] - 200 * (k + 1)) > 500
        ):
            continue
        for n in sorted(rows[i][3].keys() & rows[h][3].keys() & rows[j][3].keys()):
            b, y, c = [np.array(rows[t][3][n][:2]) for t in [i, h, j]]
            b, c = np.array([b, c]) + rng.normal(0, 0.8, (2, 2))
            a.append(
                math.dist(
                    y,
                    b + (c - b) * (rows[h][2] - rows[i][2]) / (rows[j][2] - rows[i][2]),
                )
            )
    out.append(
        dict(
            mask=k,
            n=len(a),
            mae=np.mean(a) if a else "",
            hit=np.mean(np.array(a) <= 5) if a else "",
        )
    )
dump("long19", out)
