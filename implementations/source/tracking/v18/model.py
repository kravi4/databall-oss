"""Persistent identity and motion inference, without access to the benchmark fixture."""

from links import *
from fit import coefficients
from itertools import groupby


def decode(r, paths):
    raw = json.loads(r["text"])
    names = {}
    for key, z in raw.items():
        if key not in paths or not isinstance(z, list) or len(z) != 4:
            continue
        team, n, q, source = z
        if (
            team not in ("H", "A")
            or not str(n).isdigit()
            or source not in ("read", "linked")
        ):
            continue
        if not isinstance(q, (int, float)) or not 60 <= q <= 100:
            continue
        names[key] = (
            team + ("00" if n == "00" else str(int(n))),
            q / 100 * (1 if source == "read" else 0.67),
        )
    return names


def infer(rows, paths, votes, ctx, ops, reassign):
    base = [{n: (x, y) for n, k, x, y in r["p"]} for r in rows]
    seq = [d.copy() for d in base]
    obs = defaultdict(list)
    for k, (n, w) in votes.items():
        for i, p, _ in paths[k]:
            if n in ctx[i]["line"]:
                obs[i].append((n, w, p, k))
    for _, grp in groupby(
        range(100), lambda i: (rows[i]["segment"], tuple(sorted(ctx[i]["line"])))
    ):
        ix = list(grp)
        for side in "HA":
            names = sorted(n for n in ctx[ix[0]]["line"] if n[0] == side)
            if len(names) != 5:
                continue
            support = np.zeros((5, 5))
            count = Counter()
            for i in ix:
                seen = [n for n in names if n in base[i]]
                candidates = [z for z in obs[i] if z[0][0] == side]
                for a, b, d in match(
                    [base[i][n] for n in seen], [z[2] for z in candidates], 4
                ):
                    n, w, p, k = candidates[b]
                    x, y = names.index(seen[a]), names.index(n)
                    support[x, y] += w * (1 - d / 5)
                    count[x, y] += 1
            if reassign:
                for x, y in np.ndindex(5, 5):
                    if x != y and count[x, y] < 5:
                        support[x, y] = -1000
                A, B = linear_sum_assignment(support + np.eye(5) * 3, maximize=True)
                mapping = {names[a]: names[b] for a, b in zip(A, B)}
                if any(k != v for k, v in mapping.items()):
                    ops["exchanges"] += 1
                    for i in ix:
                        seq[i] = {mapping.get(n, n): p for n, p in seq[i].items()}
    for i, d in enumerate(seq):
        for n, w, p, k in sorted(obs[i], key=lambda a: -a[1]):
            if n in d or w < 0.56 or sum(t[0] == n[0] for t in d) >= 5:
                continue
            if any(math.dist(a, p) < 1.75 for a in d.values()):
                continue
            near = [
                math.dist(p, seq[j][n]) - 4 * abs(i - j)
                for j in range(max(0, i - 4), min(100, i + 5))
                if n in seq[j] and rows[i]["segment"] == rows[j]["segment"]
            ]
            if near and min(near) > 3:
                continue
            d[n] = p
            ops["reads"] += 1
    return seq


def forecast(tr, i, n, s, h, coef):
    a, b, c = tr[i], tr[i - s], tr[i - 2 * s]
    if (
        n not in b
        or n not in c
        or max(math.dist(a[n], b[n]), math.dist(b[n], c[n])) > 5
    ):
        return None
    mates = [
        k for k in a if k in b and k[0] == n[0] and k != n and math.dist(a[k], b[k]) < 5
    ]
    if not mates:
        return None
    return tuple(
        a[n][j]
        + float(
            coef[h]
            @ [
                a[n][j] - b[n][j],
                b[n][j] - c[n][j],
                sum(a[k][j] - b[k][j] for k in mates) / len(mates),
                1,
            ]
        )
        for j in (0, 1)
    )


def bridge(tr, rows, ctx, coef, ops):
    seq = [dict(d) for d in tr]
    for i, d in enumerate(seq):
        for n in sorted(set(ctx[i]["line"]) - d.keys()):
            if sum(k[0] == n[0] for k in d) >= 5:
                continue
            endpoints = []
            fc = []
            for s in [1, -1]:
                for h in range(1, 7):
                    j = i - s * h
                    if (
                        not 0 <= j < 100
                        or rows[j]["segment"] != rows[i]["segment"]
                        or n not in ctx[j]["line"]
                    ):
                        break
                    if n in tr[j]:
                        endpoints.append((tr[j][n], h))
                        if (
                            0 <= j - 2 * s < 100
                            and rows[j - 2 * s]["segment"] == rows[i]["segment"]
                        ):
                            v = forecast(tr, j, n, s, h, coef)
                            if v:
                                fc.append((v, h))
                        break
            if len(endpoints) == 2:
                (x, a), (y, b) = endpoints
                if math.dist(x, y) > 4.8 * (a + b):
                    continue
                linear = tuple((x[t] * b + y[t] * a) / (a + b) for t in [0, 1])
                estimates = [(p, h) for p, h in fc if math.dist(p, linear) < 6]
                pos = tuple(
                    (linear[z] + sum(p[z] / h for p, h in estimates))
                    / (1 + sum(1 / h for p, h in estimates))
                    for z in (0, 1)
                )
            elif fc and fc[0][1] <= 3:
                pos = fc[0][0]
            else:
                continue
            if (
                0 <= pos[0] <= 94
                and 0 <= pos[1] <= 50
                and all(math.dist(p, pos) > 1.5 for p in d.values())
            ):
                d[n] = pos
                ops["motion"] += 1
    return seq


def pack(tr, base):
    ids = {}
    seq = []
    for i, d in enumerate(tr):
        ps = []
        for n, p in sorted(d.items()):
            if (
                i == 0
                or base[i]["segment"] != base[i - 1]["segment"]
                or n not in tr[i - 1]
                or math.dist(tr[i - 1][n], p) > 7
            ):
                ids[n] = f"{n}:{i}"
            ps.append([n, ids[n], *p])
        seq.append(dict(segment=base[i]["segment"], p=ps))
    return seq


def main():
    assert (
        hashlib.sha256((I / "predictions.json.gz").read_bytes()).hexdigest()
        == (I / "seal.txt").read_text().strip()
    )
    ctx = read("context")
    base = read("predictions")
    coef = coefficients()
    records = {
        r["clip"]: r
        for r in [
            json.loads(p.read_text()) for p in sorted(Path("requests").glob("*.json"))
        ]
        if r["status"] == "STOP"
    }
    assert len(records) == 84
    out = {k: base[k] for k in ("v14", "v15", "v16")}
    audit = []
    for key in ("motion", "reads", "identity", "v17"):
        out[key] = {}
    for u, rows in sorted(out["v16"].items()):
        paths = json.load(open("tracks/" + u + ".json"))
        v = decode(records[u], paths)
        tr = [{n: (x, y) for n, k, x, y in r["p"]} for r in rows]
        ops = Counter(reads=0, exchanges=0, motion=0)
        conservative = infer(rows, paths, v, ctx[u], Counter(), False)
        identity = infer(rows, paths, v, ctx[u], ops, True)
        for k, results in [
            ("motion", bridge(tr, rows, ctx[u], coef, Counter())),
            ("reads", conservative),
            ("identity", identity),
            ("v17", bridge(identity, rows, ctx[u], coef, ops)),
        ]:
            out[k][u] = pack(results, rows)
        audit.append(dict(clip=u, paths=len(paths), voted=len(v), **ops))
    dump("operations", audit)
    with gzip.GzipFile(O / "predictions.json.gz", "wb", mtime=0) as f:
        f.write(json.dumps(out, separators=(",", ":")).encode())
    (O / "seal.txt").write_text(
        hashlib.sha256((O / "predictions.json.gz").read_bytes()).hexdigest()
    )


if __name__ == "__main__":
    main()
