import numpy as np, cv2 as cv, ast, os, time, json, hashlib
from pathlib import Path

cv.setNumThreads(1)
D = Path(os.environ["V25"])
# Extract pure normalized DLT and projection from archival code. No cache-reading imports.
source = Path("../../tracking/v27/geometry21.py")
module = ast.parse(source.read_text())
module.body = [
    v
    for v in module.body
    if isinstance(v, ast.FunctionDef) and v.name in ("warp", "dlt")
]
exec(compile(module, str(source), "exec"))


def image(data):
    return cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)


def records(p):
    with p.open("rb") as f:
        for _ in range(18):
            yield f.read(int.from_bytes(f.read(4), "little"))


def glyph(i):
    a = np.zeros((17, 15), np.uint8)
    cv.putText(a, str(i), (2, 13), cv.FONT_HERSHEY_SIMPLEX, 0.50, 255, 1, cv.LINE_AA)
    return a


templates = np.stack([glyph(i) for i in range(1, 6)]).reshape(5, -1).astype(float)
templates /= np.linalg.norm(templates, axis=1, keepdims=True)


def centers(mask):
    cnt, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    return [cv.boundingRect(c) for c in cnt]


def detect(data):
    im = image(data)
    pts = [
        (x + (w - 1) / 2, y + (h - 1) / 2)
        for x, y, w, h in centers(cv.inRange(im, (151, 155, 0), (255, 255, 110)))
        if 6 <= w <= 14 and 6 <= h <= 14
    ]
    if len(pts) != 4:
        return []
    a = np.array(sorted(pts, key=lambda a: a[1])).reshape(2, 2, 2)
    a = np.array([sorted(g, key=lambda v: v[0]) for g in a]).reshape(4, 2)
    if min(a[1, 0] - a[0, 0], a[3, 0] - a[2, 0]) < 110:
        return []
    H = dlt(a, np.array([[61, 0], [83, 0], [61, 50], [83, 50]]))
    rows = []
    for team, (lo, hi) in enumerate(
        [((118, 0, 0), (255, 123, 108)), ((0, 0, 131), (120, 99, 255))]
    ):
        mask = cv.inRange(im, lo, hi)
        for x, y, w, h in centers(mask):
            if not (12 <= w <= 17 and 13 <= h <= 19):
                continue
            i = x + w // 2
            j = y + h // 2
            if not (8 < i < 471 and 18 < j < 278):
                continue
            patch = im[j - 8 : j + 9, i - 7 : i + 8]
            white = np.maximum(0, patch.min(2).astype(float) - 64).ravel()
            logit = templates @ white / max(1, np.linalg.norm(white))
            app = im[j - 16 : j - 13, i - 3 : i + 4].mean((0, 1)) / 255
            rows.append([team, i, j + 18, *logit, *app])
    if not rows:
        return []
    b = np.array(rows)
    xy = warp(H, b[:, 1:3])
    return np.c_[b, xy]


def extract(batch):
    result = np.full((len(batch), 18, 14, 13), np.nan, dtype="f")
    for i, fs in enumerate(batch):
        for j, fr in enumerate(fs):
            a = detect(fr)
            if len(a):
                result[i, j, : min(14, len(a))] = a[:14]
    return result


def policy_data(obs):
    # one row for each half-second. Features use only previously queried observations.
    valid = np.isfinite(obs[..., 0])
    counts = valid.sum(2)
    conf = np.nan_to_num(obs[..., 3:8]).max(-1)
    c = conf.sum(2) / counts.clip(1)
    pos = np.nansum(obs[..., 11:], axis=2) / counts.clip(1)[..., None]
    return counts, c, pos


def dataset(obs, truth):
    n = len(obs)
    counts, c, pos = policy_data(obs)
    feats = []
    labels = []
    for i in range(2, 17):
        for lag in range(1, min(i, 5)):
            j = i - lag
            f = features(counts, c, pos, i, j, j - 1)
            feats.append(f)
            labels.append(
                np.linalg.norm(truth[:, i - 2] - truth[:, max(0, j - 2)], axis=-1).mean(
                    1
                )
                ** 2
            )
    return np.concatenate(feats), np.concatenate(labels)


def features(counts, c, pos, i, j, k):
    return np.stack(
        [
            np.ones(len(c)),
            np.broadcast_to(i - j, (len(c),)),
            counts[np.arange(len(c)), j] / 10,
            c[np.arange(len(c)), j],
            np.linalg.norm(
                pos[np.arange(len(c)), j] - pos[np.arange(len(c)), k], axis=1
            ).clip(max=25)
            / 10,
            np.full(len(c), i / 17),
        ],
        1,
    )


def dev():
    from sim25 import frames

    with np.load(Path(os.environ["Z"]) / "L.npz") as z:
        x = z["x"][:96].copy()
        b = z["initial"][:96].copy()
        ref = z["hist"][:96, 0, 0].copy()
        for a in [x, b, ref]:
            flip = b[:, 10, 0] < 47 if a is x else a[:, 10, 0] < 47
            a[flip, ..., 0] = 94 - a[flip, ..., 0]
        obs = extract([frames(dict(x=x, initial=b, ref=ref), i) for i in range(len(x))])
    np.save(D / "dev.npy", obs)
    X, y = dataset(obs, x[:, 4::5, :10])
    w = []
    for seed in (17, 27, 41):
        ix = np.random.default_rng(seed).integers(len(X), size=len(X))
        w.append(np.linalg.solve(X[ix].T @ X[ix] + np.eye(6), X[ix].T @ y[ix]))
    v = obs[:, :, :, 0]
    print("count", np.isfinite(v).sum() / 96 / 18)
    a = obs[:, 2:]
    dist = np.linalg.norm(a[..., None, 11:] - x[:, 4::5, None, :10], axis=-1)
    ok = np.isfinite(a[..., 0])
    hit = dist.argmin(3) == np.nan_to_num(a[..., 0]) * 5 + a[..., 3:8].argmax(3)
    print("ocr", hit[ok].mean(), "err", np.nanmedian(dist.min(3)))
    Path("evidence/policy.json").write_text(json.dumps(w, default=lambda z: z.tolist()))


if __name__ == "__main__":
    dev()
