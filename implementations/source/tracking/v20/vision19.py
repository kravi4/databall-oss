from sensors import *
import os
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge

D = Path(os.environ["D"])


def court():
    xy = []

    def line(x, y, a, b):
        xy.extend(np.linspace([x, y], [a, b], int(math.hypot(a - x, b - y) * 2) + 1))

    for x in [0, 47, 94]:
        line(x, 0, x, 50)
    for y in [0, 50]:
        line(0, y, 94, y)
    for x in [0, 94]:
        d = 1 if x == 0 else -1
        for y in [17, 33]:
            line(x, y, x + d * 19, y)
        line(x + d * 19, 17, x + d * 19, 33)
        for y in [3, 47]:
            line(x, y, x + d * 14, y)
        for a, r, t in [
            (5.25, 23.75, np.arcsin(22 / 23.75)),
            (19, 6, np.pi),
            (5.25, 4, np.pi / 2),
        ]:
            for q in np.linspace(-t, t, round(4 * t * r)):
                xy.append([x + d * (a + r * np.cos(q)), 25 + r * np.sin(q)])
    return np.array(xy)


grid = np.array([(x, y) for x in [-1, 0, 1] for y in [-1, 0, 1]])


def train():
    rng = np.random.default_rng(19)
    X = []
    Y = []
    for _ in range(5000):
        target = rng.uniform(-1, 1, 2)
        cost = np.linalg.norm(grid - target, axis=1) + rng.normal(0, 0.2, 9)
        X.append(np.exp(-cost))
        Y.append(target)
    m = Ridge(0.1).fit(X, Y)
    np.savez("weights/camera.npz", w=m.coef_, b=m.intercept_)


def main():
    pts = court()
    pr = read("priors")
    train()
    m = np.load("weights/camera.npz")
    w = m["w"]
    bias = m["b"]
    for u, pri in pr.items():
        z = np.load(D / (u + ".npz"))
        t = z["t"]
        digits = z["digits"]
        roi = (
            digits[:, 18:29, 446:456]
            if u.startswith("00215")
            else (
                digits[:, 41:60, 610:622]
                if u.startswith("00225")
                else digits[:, 35:47, 445:456]
            )
        )
        sig = np.abs(np.diff(roi.astype(float), axis=0)).mean((1, 2))
        state, raw = clock(json.load(open("cache/" + u + ".ocr")))
        anchors = []
        for i, v in raw.items():
            if 0 <= i < 95 and raw.get(i + 5) == v - 1:
                k = np.flatnonzero((t[:-1] >= i * 200 + 65) & (t[:-1] < i * 200 + 1100))
                j = k[sig[k].argmax()]
                if sig[j] > 5:
                    anchors.append([(t[j] + t[j + 1]) / 2, v - 1, sig[j]])
        edges = np.unpackbits(z["edge"], axis=1).reshape(100, 360, 640)
        cams = np.zeros((100, 4))
        for i, r in enumerate(pri):
            if r["H"] is None:
                continue
            h = np.linalg.inv(r["H"])
            xy = (pts[None] - grid[:, None]) @ h[:2, :2].T + h[:2, 2]
            xy /= ((pts[None] - grid[:, None]) @ h[2, :2] + h[2, 2])[..., None]
            keep = (
                (xy[:, :, 0] > 5)
                & (xy[:, :, 0] < 634)
                & (xy[:, :, 1] > 30)
                & (xy[:, :, 1] < 280)
            ).all(0)
            if keep.sum() < 55:
                continue
            xy = xy[:, keep].round().astype(int)
            dist = distance_transform_edt(1 - edges[i])
            score = np.exp(-dist[xy[:, :, 1], xy[:, :, 0]] / 2).mean(1)
            f = np.exp((score - score.max()) * 13)
            cams[i] = [*np.clip(w @ f + bias, -1, 1), score[4], score.max() - score[4]]
        np.savez_compressed(
            "obs/" + u + ".npz",
            cam=cams,
            anchors=np.array(anchors).reshape(-1, 3),
            foot=z["foot"].reshape(-1, 9),
            ball=z["ball"].reshape(-1, 6),
            times=t,
            change=sig,
        )
        print(u, len(anchors), flush=True)


if __name__ == "__main__":
    main()
