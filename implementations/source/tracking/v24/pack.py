import math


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
