"""Camera geometry, sparse OCR state decoding, ball trajectory hypotheses."""

from links import *
import re


def clock(data):
    # 0.2 s grid, latents signed stationary / running. Rounded interval emissions.
    o = {}
    for k, words in data.items():
        m = re.search(r"(?<!\d)(1[0-2]|[0-9]):([0-5][0-9])(?!\d)", " ".join(words))
        if m:
            o[int(k)] = int(m[1]) * 60 + int(m[2])
    if not o:
        return {}, o
    a = np.arange(3601) * 0.2
    state = np.zeros((2, len(a)))
    back = []
    for i in range(-150, 126):
        prev = np.stack([state, np.roll(state, -1, axis=1)])
        prev[1, :, -1] = 1e5
        prev[0, 1] += 0.35
        prev[1, 0] += 0.35
        back.append(prev.argmin(1))
        state = prev.min(1)
        if i in o:
            state += np.minimum(3, np.maximum(abs(a - o[i] + 0.35) - 0.5, 0) ** 2 * 4)
    mode, ix = np.unravel_index(state.argmin(), state.shape)
    result = {}
    for i in range(125, -151, -1):
        result[i] = [round(float(a[ix]), 2), int(mode)]
        mode, ix = back[i + 150][mode, ix], ix + mode
    return result, o


def transform(H, p):
    a, b, c = H @ np.array([*p, 1.0])
    return np.array([a, b]) / c if abs(c) > 1e-8 else np.array([-1000.0, -1000.0])


def valid(p):
    return 0 <= p[0] <= 94 and 0 <= p[1] <= 50


def invert(H):
    try:
        return np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None


def geometry(pri, cache):
    # Transport neighboring plane projections to a common frame using background correspondences.
    h = {i: np.array(r["H"]) for i, r in enumerate(pri) if r["H"] is not None}
    cams = {i: np.array(r["cam"][0]) for i, r in cache.items() if r["cam"]}
    before = {}
    for i in range(-1, -151, -1):
        j = min(0, i + 1 if i >= -12 else i + 5)
        if i not in cache:
            continue
        j = min(k for k in cache if k > i)
        if j not in cams or j not in h:
            break
        h[i] = h[j] @ cams[j]
        before[i] = [
            q.tolist()
            for typ, x, y, b, p in cache[i]["boxes"]
            if typ == 5 and p > 0.3 and valid(q := transform(h[i], (x, y)))
        ]
    alt = {}
    for i in range(100):
        if i not in h:
            continue
        cand = []
        if i - 1 in h and i in cams and not pri[i]["cut"]:
            inv = invert(cams[i])
            if inv is not None:
                cand.append(h[i - 1] @ inv)
        if i + 1 in h and i + 1 in cams and not pri[i + 1]["cut"]:
            cand.append(h[i + 1] @ cams[i + 1])
        if cand:
            alt[i] = cand
    return h, alt, before


def refine(p, H, other):
    if H is None or not other:
        return p
    inv = invert(H)
    if inv is None:
        return p
    xy = transform(inv, p)
    if not (0 < xy[0] < 640 and 0 < xy[1] < 360):
        return p
    pts = [v for mat in other if valid(v := transform(mat, xy)) and math.dist(p, v) < 3]
    if not pts:
        return p
    return np.mean([p, p, *pts], 0).tolist()


def ball(obs, pri, h, cache):
    # Filter native candidates near sample center. Project at alternative heights using the camera eye.
    beam = [(0, [], None, None)]
    for i, row in enumerate(pri):
        if row["cut"]:
            beam = [(0, beam[0][1], None, None)]
        cand = []
        if row["b"] is not None:
            cand.append((row["b"], 1.1, "prior"))
        if i in h and row["eye"]:
            eye = row["eye"]
            for x, y, w, k, q, *_ in sorted(obs[i]["balls"], key=lambda z: -z[4])[:3]:
                if q < 0.02 or eye[2] < 15:
                    continue
                xy = transform(h[i], (x, y))
                for z in [2, 5, 9, 13]:
                    a = xy + (eye[:2] - xy) * z / eye[2]
                    if valid(a):
                        cand.append(
                            (
                                a.tolist(),
                                -math.log(q + 0.001) + 0.12 * abs(z - 5),
                                "ray",
                            )
                        )
            for typ, x, y, k, q in cache[i]["boxes"]:
                if typ == 37 and eye[2] > 15:
                    xy = transform(h[i], (x, y - k / 2))
                    a = xy + (eye[:2] - xy) * 5 / eye[2]
                    if valid(a):
                        cand.append((a.tolist(), -math.log(q + 0.001), "tiny"))
        new = []
        for p, c, tag in cand + [(None, 3.8, "unknown")]:
            choices = []
            for cost, path, b, a in beam:
                extra = 0
                if p and b:
                    extra = min(5, math.dist(p, b) ** 2 / 80)
                    if a:
                        extra += min(
                            2, math.dist(p, [2 * x - y for x, y in zip(b, a)]) ** 2 / 60
                        )
                choices.append((cost + c + extra, path + [(p, tag)], p, b))
            new.append(min(choices, key=lambda x: x[0]))
        beam = sorted(new, key=lambda x: x[0])[:8]
    return beam[0][1]


def evidence(u, pri, cache, h):
    a = np.load(f"features/{u}.npz")
    pose = np.load(f"pose/{u}.npz")
    net = np.load(f"embedding/{u}.npz")
    ankle = {int(k): q[15:17] for k, q in zip(pose["idx"], pose["points"])}
    frames = read("native/" + u)["frames"]
    t = np.array([z["ms"] for z in frames])
    obs = [frames[int(abs(t - i).argmin())] for i in range(100, 20000, 200)]
    b = a["box"]
    ix = a["ix"]
    q = net["q"]
    x = net["x"].astype(float)
    ocr = a["ocr"] / 255
    candidates = [[] for _ in range(100)]
    for k, r in enumerate(b):
        i = int(ix[k, 0])
        p = r[5:7].astype(float)
        foot = None
        if not valid(p):
            continue
        if k in ankle and i in h:
            pts = ankle[k]
            pts = pts[pts[:, 2] > 0.48, :2]
            if len(pts):
                z = transform(h[i], pts.mean(0))
                if valid(z) and math.dist(z, p) < 3:
                    foot = z
        candidates[i].append((p, float(q[k]), x[k], ocr[k], foot))
    for i in range(100):
        if i not in h:
            continue
        for typ, xx, y, bh, prob in cache[i]["boxes"]:
            if typ != 5 or prob < 0.4:
                continue
            p = transform(h[i], (xx, y))
            if valid(p) and not any(math.dist(v[0], p) < 1.5 for v in candidates[i]):
                candidates[i].append((p, prob, None, None, None))
    return candidates, obs
