import os, json, hashlib, gzip, time, sys
from pathlib import Path
from fractions import Fraction
import cv2, av, numpy as np

D = Path(os.environ["D"])
av.logging.set_level(av.logging.PANIC)
cv2.setNumThreads(1)


def process(c):
    start = time.time()
    u = c["id"]
    raw = json.load(gzip.open("inputs/native/" + u + ".json.gz"))
    r = raw["frames"]
    ts = np.array([t["ms"] for t in r])
    ind = {int(abs(ts - t).argmin()): i for i, t in enumerate(range(100, 20000, 200))}
    n = 0
    sha = hashlib.sha256()
    edges = []
    digits = []
    balls = []
    feet = []
    jpg = []
    with av.open(
        str(D / (c["game"] + ".mp4")),
        options={"probesize": "2048", "analyzeduration": "1"},
    ) as src:
        v = src.streams.video[0]
        v.thread_count = 2
        epoch = Fraction(src.start_time or 0, av.time_base) + c["offset"]
        src.seek(int((epoch - 0.3) / v.time_base), stream=v)
        for frame in src.decode(video=0):
            t = frame.pts * v.time_base - epoch
            if t < 0:
                continue
            if t >= 20:
                break
            assert frame.pts == r[n]["pts"]
            im = np.ascontiguousarray(frame.to_ndarray(format="bgr24"))
            sha.update(im)
            pic = cv2.resize(im, (640, 360))
            gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
            digits.append(gray[286:].copy())
            if n in ind:
                i = ind[n]
                f = r[n]
                if i in [12, 47, 82]:
                    jpg.append(pic[286:].copy())
                mask = cv2.Canny(gray, 55, 130)
                mask[296:] = 0
                a = []
                for j, (x, y, w, h, q, *_) in enumerate(f["people"]):
                    x1, x2 = max(0, int(x - w * 0.5)), min(640, int(x + w * 0.5))
                    y1, y2 = max(0, int(y - h * 0.5)), min(360, int(y + h * 0.5))
                    mask[y1:y2, x1:x2] = 0
                    if y2 - y1 < 30 or x2 - x1 < 8:
                        continue
                    patch = cv2.resize(pic[y1:y2, x1:x2], (24, 48))
                    s = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                    colors = np.median(patch[9:25, 6:18], axis=(0, 1))
                    # Local contrast relative to the floor on both sides of the ankle band
                    sub = patch[39:].astype(float)
                    floor = np.median(sub[:, [0, 1, 22, 23]], axis=(0, 1))
                    weights = np.clip(np.linalg.norm(sub - floor, axis=-1) - 40, 0, 80)
                    weights[:, :3] = 0
                    weights[:, 21:] = 0
                    a.append(
                        [
                            i,
                            j,
                            x,
                            y + h * 0.5,
                            q,
                            *colors,
                            (
                                (
                                    (weights.sum(0) @ np.arange(24))
                                    / (weights.sum() + 1e-6)
                                    - 11.5
                                )
                                * w
                                / 24
                                if weights.sum() > 500
                                else 0
                            ),
                        ]
                    )
                feet.extend(a)
                # Court pixels near white markings; store compact edge maps in private scratch
                edges.append(np.packbits(mask > 0))
                for x, y, w, h, q, *_ in f["balls"][:6]:
                    roi = pic[
                        max(0, int(y - h / 2)) : int(y + h / 2),
                        max(0, int(x - w / 2)) : int(x + w / 2),
                    ]
                    if roi.size:
                        b, g, red = roi.astype(float).mean((0, 1))
                        balls.append([i, x, y, q, red - b, red - g])
            n += 1
    assert len(edges) == 100 and n == len(r) and sha.hexdigest() == raw["raw"], (u, n)
    np.savez(
        D / (u + ".npz"),
        digits=np.stack(digits),
        edge=np.stack(edges),
        t=ts,
        foot=np.array(feet),
        ball=np.array(balls),
    )
    cv2.imwrite(str(D / (u + ".jpg")), np.vstack(jpg))
    (D / (u + ".done")).write_text(str(time.time() - start))
    print(u, n, flush=True)


if __name__ == "__main__":
    clips = json.load(open("inputs/manifest.json"))[int(sys.argv[1]) :: 2]
    for loop in range(1400):
        todo = [c for c in clips if not (D / (c["id"] + ".done")).exists()]
        if not todo:
            break
        for c in todo:
            if (D / (c["id"] + ".ready")).exists():
                process(c)
        time.sleep(1)
