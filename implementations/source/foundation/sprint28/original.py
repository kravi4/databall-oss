import sys, os

sys.path.insert(0, "../sprint27")
from percept import *

O = D
R = Path(os.environ["D28"])
query = np.arange(0, 401, 2)
keep = (times >= 0) & (times % 2 == 0)


def geometry(x, i):
    t = query[:, None] / 25
    scale = 10.6 + 1.99 * np.sin(i + t * 0.27)
    center = 72 + np.clip((x[:, 10:11, 0] - 72) * 0.43, -6, 6)
    skew = np.where(t >= 6 + i % 6, 0.39, -0.29)
    k = 252 - scale * center
    y = x[..., 1]
    u = (scale * x[..., 0] + (skew + 0.48) * (y - 25) + k) / (1 + 0.002 * y)
    v = (4.15 * y + 43) / (1 + 0.002 * y)
    return np.c_[scale, skew + 0.48, k], np.rint(np.stack([u, v], -1)).astype(np.int32)


def layer(i, j, x, uv):
    m = np.zeros((288, 480), np.uint8)
    for slot in x[:10, 1].argsort():
        n = int(slot)
        p, q = map(int, uv[n])
        a = q - 17 - (n * i + n + i) % 3
        w = 7 + (i + n) % 2
        cv.rectangle(m, (p - w, a - 8), (p + w, a + 8), n + 1, -1)
    cv.circle(m, tuple(uv[10] - [9, 13]), 4, 11, -1)
    if 5 < query[j] / 25 < 8 and i % 4 == 0:
        m[103:214, :193] = 0
    return m


def batch(i):
    x = np.load(O / "O.npy", mmap_mode="r")[i, query + 50]
    W = dict(np.load(O / "weights.npz"))
    h, uv = geometry(x, i)
    orig = np.load(O / f"p{i}.npz")["a"][keep]
    out = np.full_like(orig, np.nan)
    out[:, :, 14:16] = orig[:, :, 14:16]
    state = np.zeros((201, 10), np.int8)
    boxes = np.zeros((201, 10, 4), np.int16)
    bits = np.zeros((201, 10, 37), np.uint8)
    ids = np.full((2, 201, 14), -1, "i1")
    prev = None
    data = (f for f, ok in zip(stream(i), keep) if ok)
    for j, fr in enumerate(data):
        im = image(fr)
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        m = layer(i, j, x[j], uv[j])
        if j in (0, 82, 200):
            _, actual, feet = render(x[j], i, query[j] / 25, True)
            assert np.array_equal(m, actual) and np.array_equal(feet, uv[j])
        group = []
        for n in range(10):
            u, v = map(int, uv[j, n])
            a = v - 17 - (n * i + n + i) % 3
            if not (0 <= u < 480 and 0 <= v < 288):
                continue
            state[j, n] = 1
            l = max(u - 8, 0)
            top = max(a - 8, 0)
            cut = m[top : max(a + 9, 0), l : u + 9] == n + 1
            if cut.sum() < 60:
                continue
            state[j, n] = 2
            bx, by, bw, bh = cv.boundingRect(cut.astype("uint8"))
            group.append(
                (u, v, n, l + bx, top + by, bw, bh, cut[by : by + bh, bx : bx + bw])
            )
        group.sort(key=lambda p: p[:2])
        patch = []
        for z, (u, v, n, l, top, bw, bh, cut) in enumerate(group):
            boxes[j, z] = [l, top, bw, bh]
            pack = np.packbits(cut)
            bits[j, z, : len(pack)] = pack
            ids[1, j, z] = n
            out[j, z, :3] = [n // 5, u, v]
            patch.append(
                cv.getRectSubPix(
                    gray, (20, 20), (l + bw // 2 - 0.5, top + bh // 2 - 0.5)
                )
            )
        if patch:
            p = np.stack(patch).reshape(len(patch), 400).astype("f") / 255
            latent = np.maximum(0, p @ W["w0"].T + W["w1"])
            z = latent @ W["w2"].T + W["w3"]
            prob = np.exp(0.7 * (z[:, :6] - z[:, :6].max(1, keepdims=True)))
            prob /= prob.sum(1, keepdims=True)
            out[j, : len(p), 3:8] = prob[:, :5]
            out[j, : len(p), 8:11] = latent.reshape(len(p), 3, 16).mean(2)
            out[j, : len(p), 13] = 1 - prob[:, 5]
        flow(out[j], gray, prev)
        prev = gray
        a = orig[j]
        d = np.linalg.norm(a[:, None, 1:3] - uv[j, None, :10], axis=-1)
        good = (d <= 6) & (a[:, 0, None] == np.arange(10) // 5)
        used = set()
        for k, n in sorted(zip(*np.where(good)), key=lambda p: d[p]):
            if ids[0, j, k] < 0 and n not in used:
                ids[0, j, k] = n
                used.add(n)
    assert np.array_equal((ids[1] >= 0).sum(1), (state == 2).sum(1))
    np.savez(
        R / f"g{i}.npz", out=out, h=h, ids=ids, state=state, boxes=boxes, bits=bits
    )


if __name__ == "__main__":
    with Pool(6) as pool:
        pool.map(batch, range(1200))
