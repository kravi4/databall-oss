"""No evaluation labels. Offline input consists of numeric observations and archived V17 rows."""

from sensors import *
from model import pack
import time, sys
from itertools import groupby
from scipy.linalg import solveh_banded


def fill(tr, n, i, p, ctx):
    if (
        valid(p)
        and n in ctx[i]["line"]
        and n not in tr[i]
        and len(tr[i]) < 10
        and not any(math.dist(q, p) < 1.45 for q in tr[i].values())
    ):
        tr[i][n] = list(p)
        return True
    return False


def clone(tr):
    return [dict(x) for x in tr]


def pre(tr, before, ctx, window=30):
    out = clone(tr)
    if not before:
        return out
    for n in ctx[0]["line"]:
        first = next((j for j in range(6) if n in tr[j]), None)
        if first is None:
            continue
        p = np.array(tr[first][n])
        v = np.array(tr[first + 1].get(n, p)) - p
        candidates = []
        for j, pts in before.items():
            if j < -window * 5 or j < -10:
                continue
            for a in pts:
                err = math.dist(a, p - v * (first - j))
                if err < 3 + abs(j) * 0.4 and math.dist(a, p) < 4 * (first - j):
                    candidates.append((err + 0.3 * abs(j), j, a))
        if not candidates:
            continue
        _, j, a = min(candidates)
        for i in range(first):
            fill(out, n, i, p + (a - p) * (first - i) / (first - j), ctx)
        if first == 0 and math.dist(a, p) < 4:
            out[0][n] = (0.86 * p + 0.14 * np.array(a)).tolist()
    return out


def observations(tr, c):
    gallery = defaultdict(list)
    matches = []
    for i, d in enumerate(tr):
        names = list(d)
        m = {}
        if names and c[i]:
            dist = cdist(list(d.values()), [r[0] for r in c[i]])
            for a, b in zip(*linear_sum_assignment(np.minimum(dist, 4))):
                if dist[a, b] > 3.5:
                    continue
                n = names[a]
                m[n] = c[i][b]
                p, q, x, o, f = c[i][b]
                if dist[a, b] < 2 and q > 0.6 and x is not None:
                    gallery[n].append((i, x))
        matches.append(m)
    proto = {}
    for n, s in gallery.items():
        x = np.mean([a for _, a in s], 0)
        proto[n] = x / (np.linalg.norm(x) + 1e-8)
    return matches, proto


def viterbi(tr, rows, match, proto, beam):
    # Keep alternative permutations of each same-team assignment across a camera shot.
    result = clone(tr)
    changes = 0
    for _, ix in groupby(range(100), lambda i: rows[i]["segment"]):
        ids = list(ix)
        for team in "AH":
            prev = [(0, {}, {}, [])]
            for i in ids:
                names = [n for n in tr[i] if n[0] == team]
                orig = {n: n for n in names}
                swaps = [orig] + [
                    {**orig, a: b, b: a}
                    for j, a in enumerate(names)
                    for b in names[:j]
                    if math.dist(tr[i][a], tr[i][b]) < 20
                ]
                new = []
                for m in swaps:
                    pos = {a: tr[i][b] for a, b in m.items()}
                    appearance = 0
                    for n, k in m.items():
                        r = match[i].get(k)
                        if r is None:
                            continue
                        p, q, x, o, f = r
                        if x is not None and n in proto:
                            appearance += 1.2 * q * (1 - float(x @ proto[n]))
                        if o is not None and n[1:].isdigit():
                            appearance -= 1.2 * o[int(n[1:])]
                    cost = appearance + 0.75 * (m != orig)
                    options = []
                    for old, last, prior, path in prev:
                        z = old + cost
                        for n, p in pos.items():
                            if n in last:
                                x, y = last[n]
                                a, b = prior.get(n, last[n])
                                dist = math.hypot(
                                    p[0] - x - 0.65 * (x - a), p[1] - y - 0.65 * (y - b)
                                )
                                z += min(12, dist**2 / 9)
                        options.append((z, pos, last, path + [pos]))
                    new.append(min(options, key=lambda z: z[0]))
                prev = sorted(new, key=lambda z: z[0])[:beam]
            for i, pos in zip(ids, prev[0][-1]):
                changes += sum(tr[i][n] != p for n, p in pos.items())
                result[i].update(pos)
    return result, changes


def recover(tr, rows, c, proto, ctx):
    out = clone(tr)
    for i, d in enumerate(tr):
        names = sorted(set(ctx[i]["line"]) - set(d))
        free = [
            r
            for r in c[i]
            if r[1] > 0.28 and not any(math.dist(r[0], x) < 1.7 for x in d.values())
        ]
        if not names or not free:
            continue
        cost = np.full((len(names), len(free) + len(names)), 6.0)
        for j, n in enumerate(names):
            closest = []
            for step in (-1, 1):
                for a in range(1, 7):
                    k = i + a * step
                    if not 0 <= k < 100 or rows[k]["segment"] != rows[i]["segment"]:
                        break
                    if n in tr[k]:
                        p = np.array(tr[k][n])
                        v = np.zeros(2)
                        if 0 <= k + step < 100 and n in tr[k + step]:
                            v = np.clip(p - tr[k + step][n], -3, 3)
                        closest.append((p + v * min(a, 3), a))
                        break
            if not closest:
                continue
            for b, (p, q, x, o, f) in enumerate(free):
                motion = np.mean(
                    [math.dist(p, z) ** 2 / (2 + h * 0.85) ** 2 for z, h in closest]
                )
                sim = float(x @ proto[n]) if x is not None and n in proto else 0.4
                cost[j, b] = (
                    motion
                    + 2 * (1 - sim)
                    - math.log(q + 0.01)
                    + 0.25 * min(h for _, h in closest)
                )
        for j, b in zip(*linear_sum_assignment(cost)):
            if b < len(free) and cost[j, b] < 5.4:
                fill(out, names[j], i, free[b][0], ctx)
    return out


def complete(tr, rows, ctx, span):
    out = clone(tr)
    for n in sorted(set().union(*tr)):
        seen = [i for i, p in enumerate(tr) if n in p]
        for a, b in zip(seen, seen[1:]):
            if b - a > span or b == a + 1 or rows[a]["segment"] != rows[b]["segment"]:
                continue
            p = np.array(tr[a][n])
            d = np.array(tr[b][n]) - p
            if np.linalg.norm(d) > 4.5 * (b - a):
                continue
            for i in range(a + 1, b):
                fill(out, n, i, p + d * (i - a) / (b - a), ctx)
        for k in seen:
            for s in (-1, 1):
                if not 0 <= k - s < 100 or n not in tr[k - s]:
                    continue
                if not 0 <= k + s < 100 or n in out[k + s]:
                    continue
                p = np.array(tr[k][n])
                v = p - tr[k - s][n]
                if np.linalg.norm(v) > 4.5:
                    continue
                for j in range(1, min(5, span)):
                    i = k + s * j
                    if (
                        not 0 <= i < 100
                        or rows[i]["segment"] != rows[k]["segment"]
                        or n in out[i]
                    ):
                        break
                    if not fill(out, n, i, p + v * (0.82 ** (j - 1)) * j, ctx):
                        break
    return out


def smooth(tr, rows, lam):
    # IRLS robust, constant velocity Gaussian smoother, banded normal equations.
    out = clone(tr)
    for n in sorted(set().union(*tr)):
        segments = []
        for i, r in enumerate(tr):
            if n not in r:
                continue
            if (
                not segments
                or i != segments[-1][-1] + 1
                or rows[i]["segment"] != rows[i - 1]["segment"]
            ):
                segments.append([])
            segments[-1].append(i)
        for ids in segments:
            k = len(ids)
            if k < 3:
                continue
            y = np.array([tr[i][n] for i in ids])
            x = y.copy()
            d = np.diff(np.eye(k), n=2, axis=0)
            z = lam * (d.T @ d)
            for _ in range(3):
                w = 1 / np.sqrt(1 + np.sum((x - y) ** 2, 1) / 4)
                bands = np.zeros((3, k))
                bands[0] = z.diagonal() + w
                bands[1, :-1] = z.diagonal(1)
                bands[2, :-2] = z.diagonal(2)
                x = solveh_banded(bands, w[:, None] * y, lower=True)
            for i, p in zip(ids, x):
                if valid(p) and math.dist(p, tr[i][n]) < 4:
                    out[i][n] = p.tolist()
    return out


def run(u, rows, pri, ctx, gaps):
    start = time.time()
    meta = json.load(open("cache/" + u + ".json"))
    cache = {int(i): r for i, r in meta["data"].items()}
    h, alt, before = geometry(pri, cache)
    c, obs = evidence(u, pri, cache, h)
    tr = [{n: [x, y] for n, k, x, y in r["p"]} for r in rows]
    m, proto = observations(tr, c)

    def adjust(base, camera=True, pose=True):
        out = clone(base)
        for i, d in enumerate(base):
            for n, p in d.items():
                xy = refine(p, h.get(i), alt.get(i)) if camera else p
                if pose and n in m[i] and m[i][n][-1] is not None:
                    r = m[i][n]
                    xy = (np.array(xy) + 0.35 * (r[-1] - r[0])).tolist()
                if valid(xy):
                    out[i][n] = xy
        return out

    def neural(base, which=3):
        out = clone(base)
        for r in gaps:
            fill(out, r[1], r[0], r[which], ctx)
        return out

    init = pre(tr, before, ctx)
    geo = adjust(init)
    beam, changes = viterbi(geo, rows, m, proto, 10)
    detected = recover(beam, rows, c, proto, ctx)
    masked = neural(detected)
    prop = complete(masked, rows, ctx, 12)
    full = smooth(prop, rows, 0.9)
    variants = {
        "init": init,
        "camera": adjust(tr, True, False),
        "foot": adjust(tr, False, True),
        "detection": recover(tr, rows, c, proto, ctx),
        "identity": viterbi(tr, rows, m, proto, 10)[0],
        "greedy": viterbi(tr, rows, m, proto, 1)[0],
        "linear": neural(tr, 2),
        "transformer": neural(tr),
        "bridge": complete(tr, rows, ctx, 12),
        "smooth": smooth(tr, rows, 0.9),
        "cumulative_geo": geo,
        "cumulative_id": beam,
        "cumulative_detect": detected,
        "cumulative_gaps": masked,
        "no_smooth": prop,
        "v18": full,
    }
    for w in [2, 5, 10, 20]:
        variants["pre" + str(w)] = pre(tr, before, ctx, w)
    for tag, a in [
        ("no_init", adjust(tr)),
        ("no_camera", adjust(init, False)),
        ("no_pose", adjust(init, True, False)),
        ("no_id", geo),
        ("no_detector", beam),
        ("no_net", detected),
        ("no_bridge", masked),
    ]:
        if tag in ("no_init", "no_camera", "no_pose"):
            a = viterbi(a, rows, m, proto, 10)[0]
        if tag in ("no_init", "no_camera", "no_pose", "no_id"):
            a = recover(a, rows, c, proto, ctx)
        if tag not in ("no_net", "no_bridge"):
            a = neural(a)
        if tag != "no_bridge":
            a = complete(a, rows, ctx, 12)
        variants[tag] = smooth(a, rows, 0.9)
    balls = ball(obs, pri, h, cache)
    result = {tag: pack(a, rows) for tag, a in variants.items()}
    for i, (p, source) in enumerate(balls):
        r = result["v18"][i]
        r["b"] = p
        r["ball_source"] = source
        provenance = {}
        vis = {}
        for n, q in full[i].items():
            if n in tr[i]:
                s = "inherited_fused"
            elif n in init[i]:
                s = "pre_roll"
            elif n in detected[i]:
                s = "proposal"
            elif n in masked[i]:
                s = "transformer"
            else:
                s = "motion"
            provenance[n] = s
            inv = invert(h[i]) if i in h else None
            if inv is None:
                vis[n] = "unknown"
                continue
            x, y = transform(inv, q)
            vis[n] = (
                "off_screen_est"
                if not (0 <= x < 640 and 0 <= y < 360)
                else "box_supported"
                if any(math.dist(q, k[0]) < 2 for k in c[i])
                else "in_view_unconfirmed"
            )
        r.update(source=provenance, visibility=vis)
    audit = dict(
        clip=u,
        pre_frames=meta["pre"],
        post_frames=meta["post"],
        native=meta["count"],
        seconds=meta["seconds"],
        camera=len(alt),
        pre_maps=len(before),
        reassigned=changes,
        gaps=len(gaps),
        inference=time.time() - start,
    )
    return result, audit


def main():
    data = json.load(gzip.open("baseline/predictions.json.gz"))["v17"]
    ctx = read("context")
    pri = read("priors")
    gaps = json.load(open("weights/gaps.json"))
    Path("runs").mkdir(exist_ok=True)
    for turn in range(1600):
        todo = [u for u in data if not Path("runs/" + u + ".gz").exists()]
        if not todo:
            break
        for u in todo:
            if not Path("cache/" + u + ".json").exists():
                continue
            res, stats = run(u, data[u], pri[u], ctx[u], gaps.get(u, []))
            p = Path("runs/" + u + ".gz")
            p.with_suffix(".tmp").write_bytes(
                gzip.compress(
                    json.dumps([res, stats], separators=(",", ":")).encode(),
                    compresslevel=1,
                    mtime=0,
                )
            )
            p.with_suffix(".tmp").replace(p)
            print(u, stats["inference"], flush=True)
        if "--once" in sys.argv:
            break
        time.sleep(3)


if __name__ == "__main__":
    main()
