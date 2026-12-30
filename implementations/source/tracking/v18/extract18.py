import av, cv2, numpy as np, onnxruntime as ort
import os, json, gzip, hashlib, time, subprocess, sys
from pathlib import Path
from fractions import Fraction

D = Path(os.environ["D"])
cv2.setNumThreads(1)
av.logging.set_level(av.logging.PANIC)
config = ort.SessionOptions()
config.intra_op_num_threads = 2
net = ort.InferenceSession(os.environ["F"] + "/yolox_tiny.onnx", config)
grid = np.vstack(
    [
        np.stack(np.meshgrid(np.arange(416 // s), np.arange(416 // s)), 2).reshape(
            -1, 2
        )
        for s in [8, 16, 32]
    ]
)
stride = np.repeat([8, 16, 32], [52**2, 26**2, 13**2])[:, None]


def detect(im):
    a = np.full((416, 416, 3), 114, "f")
    a[:234] = cv2.resize(im, (416, 234))
    z = net.run(None, {net.get_inputs()[0].name: a.transpose(2, 0, 1)[None]})[0][0]
    xy = (z[:, :2] + grid) * stride / 0.65
    wh = np.exp(z[:, 2:4]) * stride / 0.65
    out = []
    for j, t in [(5, 0.23), (37, 0.035)]:
        p = z[:, 4] * z[:, j]
        k = np.where(p > t)[0]
        if not len(k):
            continue
        boxes = np.c_[xy[k] - wh[k] / 2, wh[k]]
        for b in cv2.dnn.NMSBoxes(boxes.tolist(), p[k].tolist(), t, 0.48):
            i = k[b]
            x, y = xy[i]
            w, h = wh[i]
            if y > 360 or h > 290:
                continue
            out.append(
                [
                    int(j),
                    round(float(x), 2),
                    round(float(y + h * 0.5), 2),
                    round(float(h), 2),
                    round(float(p[i]), 3),
                ]
            )
    return out


def camera(old, gray, people):
    if old is None:
        return None
    mask = np.full_like(old, 255)
    mask[301:] = 0
    for x, y, w, h, *_ in people:
        cv2.rectangle(
            mask,
            (int(x - w * 0.5), int(y - h * 0.5)),
            (int(x + w * 0.5), int(y + h * 0.5)),
            0,
            -1,
        )
    p = cv2.goodFeaturesToTrack(old, 250, 0.015, 8, mask=mask)
    if p is None or len(p) < 14:
        return None
    q, k, e = cv2.calcOpticalFlowPyrLK(old, gray, p, None)
    ok = (k[:, 0] > 0) & (e[:, 0] < 19)
    if ok.sum() < 12:
        return None
    H, s = cv2.findHomography(p[ok], q[ok], cv2.RANSAC, 2)
    if H is None or s.sum() < 12 or s.mean() < 0.55 or abs(H[2, :2]).max() > 0.001:
        return None
    return [H.round(8).tolist(), int(s.sum()), round(float(s.mean()), 3)]


def run(c):
    u = c["id"]
    g = c["game"]
    st = c["offset"]
    start = time.time()
    meta = json.load(gzip.open("inputs/native/" + u + ".json.gz"))
    frames = meta["frames"]
    times = np.array([r["ms"] for r in frames])
    targets = {
        int(np.argmin(abs(times - t))): i for i, t in enumerate(range(100, 20000, 200))
    }
    n = 0
    digest = hashlib.sha256()
    last = None
    people = []
    out = {}
    early = 0
    late = 0
    with av.open(
        str(D / (g + ".mp4")), options={"probesize": "2048", "analyzeduration": "1"}
    ) as f:
        v = f.streams.video[0]
        v.thread_count = 2
        epoch = Fraction(f.start_time or 0, av.time_base)
        f.seek(int((epoch + st - 30.3) / v.time_base), stream=v)
        for frame in f.decode(video=0):
            t = float(frame.pts * v.time_base - epoch - st)
            if t >= 30:
                break
            if t < -30:
                continue
            if 0 <= t < 20:
                assert frames[n]["pts"] == frame.pts
                im = frame.to_ndarray(format="bgr24")
                digest.update(np.ascontiguousarray(im))
                i = targets.get(n)
                n += 1
                if i is None:
                    continue
            else:
                if t < 0:
                    early += 1
                else:
                    late += 1
                i = int(np.floor(t * 5))
                if i in out or (i % 5 and not -12 <= i < 0):
                    continue
                im = frame.to_ndarray(format="bgr24")
            pic = cv2.resize(im, (640, 360))
            gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
            C = camera(last, gray, people)
            boxes = (
                detect(pic)
                if i in (-150, -100, -50, -25, -10, -5, -2, -1, 0, 25, 50, 75, 100)
                else []
            )
            if 0 <= i < 100:
                people = frames[n - 1]["people"]
            else:
                people = [
                    [x, y - h / 2, h * 0.45, h] for j, x, y, h, q in boxes if j == 5
                ]
            last = gray
            if i in (-150, -100, -50, -25, -10, -5, 100, 125) or (
                0 <= i < 100 and i % 5 == 0
            ):
                cv2.imwrite(
                    str(D / f"{u}-{i}.png"),
                    cv2.resize(im[int(0.78 * len(im)) :], (1280, 156)),
                )
            if i in (12, 47, 82):
                cv2.imwrite(str(D / f"{u}-{i}.jpg"), pic)
            out[i] = dict(t=t, pts=frame.pts, cam=C, boxes=boxes)
    assert (
        n == len(frames)
        and digest.hexdigest() == meta["raw"]
        and all(i in out for i in range(100))
    ), (n, u)
    result = dict(
        data=out,
        count=n,
        pre=early,
        post=late,
        seconds=time.time() - start,
        hash=meta["raw"],
    )
    p = Path("cache", u + ".json")
    p.with_suffix(".tmp").write_text(json.dumps(result))
    p.with_suffix(".tmp").replace(p)
    print(u, len(out), early, late, round(result["seconds"], 2), flush=True)


if __name__ == "__main__":
    clips = json.load(open("inputs/manifest.json"))
    for turn in range(2000):
        pending = [c for c in clips if not Path("cache", c["id"] + ".json").exists()]
        if not pending:
            break
        pending = [c for c in pending if clips.index(c) % 2 == int(sys.argv[1])]
        if not pending:
            break
        for c in pending:
            if (D / (c["id"] + ".ready")).exists():
                run(c)
        time.sleep(2)
