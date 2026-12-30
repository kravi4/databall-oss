"""Masked residual inference. No scoring file access."""

from train18 import *
from collections import defaultdict

torch.set_num_threads(2)


def main():
    d = json.load(gzip.open("baseline/predictions.json.gz"))["v17"]
    line = json.load(gzip.open("inputs/context.json.gz"))
    net = Net("transformer")
    net.load_state_dict(torch.load("weights/transformer.pt", weights_only=True))
    net.eval()
    out = {}
    tasks = []
    keys = []
    for u, seq in d.items():
        tr = [{n: [x, y] for n, k, x, y in a["p"]} for a in seq]
        for t, r in enumerate(tr):
            for n in sorted(set(line[u][t]["line"]) - set(r)):
                l = next(
                    (j for j in range(t - 1, max(-1, t - 8), -1) if n in tr[j]), None
                )
                h = next((j for j in range(t + 1, min(100, t + 8)) if n in tr[j]), None)
                if (
                    l is None
                    or h is None
                    or l == 0
                    or h >= 99
                    or h - l > 8
                    or seq[l]["segment"] != seq[h]["segment"]
                    or n not in tr[l - 1]
                    or n not in tr[h + 1]
                ):
                    continue
                if math.dist(tr[l][n], tr[h][n]) > 4.8 * (h - l):
                    continue
                names = [n] + sorted((set(tr[l]) & set(tr[h])) - {n})
                if len(names) < 6:
                    continue
                f = []
                for k in names:
                    a, b = np.array(tr[l][k]), np.array(tr[h][k])
                    v = a - tr[l - 1].get(k, a)
                    w = tr[h + 1].get(k, b) - b
                    f.append(
                        [
                            *v,
                            *w,
                            *((b - a) / (h - l)),
                            *((a + (b - a) * (t - l) / (h - l)) / 50),
                            (t - l) / (h - l),
                            (h - l) / 8,
                        ]
                    )
                tasks.append((f + [list(np.mean(f, axis=0))] * (10 - len(f)))[:10])
                keys.append((u, t, n))
    if tasks:
        with torch.no_grad():
            x = torch.Tensor(np.array(tasks))
            y = torch.cat([net(a) for a in x.split(128)])[:, 0]
            for i, (u, t, n) in enumerate(keys):
                p = x[i, 0, 6:8] * 50
                out.setdefault(u, []).append(
                    [t, n, p.tolist(), (p + y[i, :2]).tolist(), float(y[i, 2])]
                )
    Path("weights/gaps.json").write_text(json.dumps(out))
    print(len(tasks))


if __name__ == "__main__":
    main()
