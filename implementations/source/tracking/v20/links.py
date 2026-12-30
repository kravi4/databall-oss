"""V16 inference. This module does not load scoring labels."""

import csv, json, math, hashlib, gzip
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

I = Path("inputs")
O = Path("results")


def read(name):
    with gzip.open(I / (name + ".json.gz")) as f:
        return json.load(f)


def dump(name, rows):
    with (O / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def project(h, xy):
    if h is None:
        return None
    a, b, c = np.dot(h, [*xy, 1])
    if abs(c) < 1e-7:
        return None
    x = float(a / c)
    y = float(b / c)
    return (x, y) if 0 <= x <= 94 and 0 <= y <= 50 else None


def match(a, b, radius):
    if not a or not b:
        return []
    d = cdist(a, b)
    l, r = linear_sum_assignment(np.where(d > radius, 1e5, d))
    return [(i, j, d[i, j]) for i, j in zip(l, r) if d[i, j] <= radius]


def chains(flow, pri, rows):
    # Flow endpoint matched to the next fresh detection. Unique bipartite links at each step.
    paths = []
    tails = []
    nlinks = 0
    for i, group in enumerate(flow["pairs"]):
        valid = []
        for x, y, a, b, conf, support in group:
            p = project(pri[i]["H"], (x, y))
            if p is not None and conf >= 0.22:
                valid.append((p, (x, y), (a, b)))
        if i and rows[i - 1]["segment"] != rows[i]["segment"]:
            tails = []
        lookup = {}
        for j, k, d in match([p for p, t in tails], [e[1] for e in valid], 14):
            tid = tails[j][1]
            if math.dist(paths[tid][-1][1], valid[k][0]) <= 6.5:
                lookup[k] = tid
                nlinks += 1
        tails = []
        for k, (pos, start, end) in enumerate(valid):
            if k in lookup:
                tid = lookup[k]
            else:
                tid = len(paths)
                paths.append([])
            paths[tid].append((i, pos, start))
            tails.append((end, tid))
    # Final flow endpoints have no new box beyond the last sample.
    if rows[-1]["segment"] == rows[-2]["segment"]:
        for end, tid in tails:
            p = project(pri[-1]["H"], end)
            if p and math.dist(paths[tid][-1][1], p) < 6:
                paths[tid].append((99, p, end))
    return [a for a in paths if len(a) >= 3], nlinks
