from sensors import *
from pack import pack
import time

W = np.load("weights/motion.npz")
params = [W["arr_" + str(i)] for i in range(6)]


def bridge(z):
    for i in [0, 2, 4]:
        z = params[i] @ z + params[i + 1]
        if i < 4:
            z = z / (1 + np.exp(-z))
    return z[:2], float(np.exp(np.clip(z[2], -2, 4)) * W["q"])


def recover(tr, r, ctx):
    out = [x.copy() for x in tr]
    unc = {}
    for i in range(2, len(tr) - 4):
        for n, b in tr[i].items():
            if n in tr[i + 1] or n not in tr[i - 2]:
                continue
            j = next(
                (j for j in range(i + 2, min(i + 12, len(tr) - 2)) if n in tr[j]), None
            )
            if (
                not j
                or n not in tr[j + 2]
                or any(r[k]["segment"] != r[i]["segment"] for k in range(i - 2, j + 3))
            ):
                continue
            dt = (j - i) * 0.2
            c = tr[j][n]
            v = (b - tr[i - 2][n]) / 0.4
            w = (tr[j + 2][n] - c) / 0.4
            if (
                math.dist(c, b) > 18 * dt
                or max(np.linalg.norm(v), np.linalg.norm(w)) > 24
            ):
                continue
            context = []
            for same in [True, False]:
                other = [
                    p
                    for p in tr[i]
                    if p != n and p in tr[i - 2] and (p[0] == n[0]) == same
                ]
                context.extend(
                    np.average(
                        [(tr[i][p] - tr[i - 2][p]) / 4 for p in other],
                        axis=0,
                        weights=[np.exp(-math.dist(tr[i][p], b) / 10) for p in other],
                    )
                    if other
                    else [0, 0]
                )
            for k in range(i + 1, j):
                u = (k - i) / (j - i)
                d, q = bridge(
                    np.r_[
                        b / [94, 50],
                        (c - b) / dt / 10,
                        v / 10,
                        w / 10,
                        dt / 10,
                        u,
                        context,
                    ]
                )
                p = b + (c - b) * u + 4 * u * (1 - u) * dt * d
                if (
                    q <= 4
                    and valid(p)
                    and n in ctx[k]["line"]
                    and len(out[k]) < 10
                    and all(math.dist(a, p) > 1.45 for a in out[k].values())
                ):
                    out[k][n] = p
                    unc[k, n] = q
    return out, unc


def main():
    pr = read("priors")
    ctx = read("context")
    for u in sorted(pr):
        start = time.time()
        v, a = json.load(gzip.open("control/" + u + ".gz"))
        r = v["v18"]
        tr = [{n: np.array([x, y]) for n, _, x, y in t["p"]} for t in r]
        z = np.load("obs/" + u + ".npz")
        cam = z["cam"]
        f = z["foot"]
        ball = z["ball"]
        em = np.load("embedding/" + u + ".npz")
        feat = np.load("features/" + u + ".npz")
        ix = feat["ix"]
        box = feat["box"]
        embedding = em["x"].astype(float)
        quality = em["q"]
        prototype = defaultdict(list)
        observations = []
        delta = {}
        move = {}
        for i, l in enumerate(tr):
            h = pr[u][i]["H"]
            d = cam[i]
            move[i] = 0.45 * d[:2] if d[2] > 0.1 and d[3] > 0.025 else np.zeros(2)
            obs = []
            observations.append(obs)
            if h is None:
                continue
            for _, j, x, y, q, b, g, red, dx in f[f[:, 0] == i]:
                if q < 0.45:
                    continue
                p = transform(h, [x + 0.4 * dx, y])
                if not valid(p):
                    continue
                ids = np.where(
                    (ix[:, 0] == i)
                    & (abs(box[:, 0] - x) < 4)
                    & (abs(box[:, 1] + box[:, 3] / 2 - y) < 5)
                )[0]
                e = embedding[ids[0]] if len(ids) and quality[ids[0]] > 0.55 else None
                obs.append((p, e))
            for j, k, dist in match(list(l.values()), [p for p, e in obs], 2.2):
                n = list(l)[j]
                p, e = obs[k]
                delta[i, n] = 0.28 * (p - l[n])
                if e is not None and dist < 1.4:
                    prototype[n].append(e)
        proto = {n: np.mean(x, 0) for n, x in prototype.items() if len(x) >= 4}
        ident = [l.copy() for l in tr]
        added = 0
        for i in range(1, 99):
            if (
                r[i - 1]["segment"] != r[i]["segment"]
                or r[i + 1]["segment"] != r[i]["segment"]
            ):
                continue
            for p, e in observations[i]:
                if (
                    e is None
                    or len(ident[i]) >= 10
                    or any(math.dist(p, x) < 2 for x in ident[i].values())
                ):
                    continue
                scores = []
                for n, vec in proto.items():
                    if n in ident[i] or n not in ctx[u][i]["line"]:
                        continue
                    dist = min(
                        [math.dist(p, tr[k][n]) for k in (i - 1, i + 1) if n in tr[k]]
                        + [20]
                    )
                    if dist < 4:
                        scores.append((e @ vec / np.linalg.norm(vec) - dist * 0.06, n))
                scores.sort(reverse=True)
                if (
                    scores
                    and scores[0][0] > 0.6
                    and (len(scores) == 1 or scores[0][0] - scores[1][0] > 0.08)
                ):
                    ident[i][scores[0][1]] = p
                    added += 1
        output = {"v18": r}
        for idon in (0, 1):
            base = ident if idon else tr
            filled, unc = recover(base, r, ctx[u])
            for motion in (0, 1):
                obs = filled if motion else base
                for camera, feet in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                    if not any([idon, motion, camera, feet]):
                        continue
                    name = "".join(
                        k for k, y in zip("CFIM", [camera, feet, idon, motion]) if y
                    )
                    if name == "CFIM":
                        name = "v19"
                    seq = pack(
                        [
                            {
                                n: np.clip(
                                    x + camera * move[i] + feet * delta.get((i, n), 0),
                                    [0, 0],
                                    [94, 50],
                                ).tolist()
                                for n, x in l.items()
                            }
                            for i, l in enumerate(obs)
                        ],
                        r,
                    )
                    if name == "v19":
                        for i, t in enumerate(seq):
                            t.update(
                                {
                                    k: (
                                        r[i][k].copy()
                                        if isinstance(r[i][k], dict)
                                        else r[i][k]
                                    )
                                    for k in [
                                        "b",
                                        "ball_source",
                                        "source",
                                        "visibility",
                                    ]
                                }
                            )
                            t["radius90"] = {}
                            for n in obs[i]:
                                if n not in tr[i]:
                                    t["source"][n] = (
                                        "appearance" if n in base[i] else "motion"
                                    )
                                    t["visibility"][n] = "inferred"
                                    if (i, n) in unc:
                                        t["radius90"][n] = unc[i, n]
                            if (
                                0 < i < 99
                                and t["b"] is None
                                and r[i - 1]["b"]
                                and r[i + 1]["b"]
                                and r[i - 1]["segment"]
                                == r[i]["segment"]
                                == r[i + 1]["segment"]
                                and math.dist(r[i - 1]["b"], r[i + 1]["b"]) < 14
                            ):
                                p = np.mean([r[i - 1]["b"], r[i + 1]["b"]], axis=0)
                                h = pr[u][i]["H"]
                                if h is not None and any(
                                    q > 0.1
                                    and rb > 10
                                    and math.dist(p, transform(h, [x, y])) < 12
                                    for _, x, y, q, rb, rg in ball[ball[:, 0] == i]
                                ):
                                    t["b"] = p.tolist()
                                    t["ball_source"] = "bridge"
                    output[name] = seq
        audit = dict(
            clip=u,
            frames=len(z["times"]),
            anchors=len(z["anchors"]),
            feet=len(delta),
            camera=sum(int(np.any(x)) for x in move.values()),
            appearance=added,
            motion=len(unc),
            seconds=time.time() - start,
        )
        with gzip.open("runs/" + u + ".gz", "wt") as g:
            json.dump([output, audit], g, separators=(",", ":"))
        print(u, audit, flush=True)


if __name__ == "__main__":
    main()
