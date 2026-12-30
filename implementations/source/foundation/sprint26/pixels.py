import sys, time, json, os, hashlib
from pathlib import Path
import cv2 as cv, numpy as np

sys.path.insert(0, "../sprint25")
from vision25 import image, warp, dlt, centers, templates
from sim26 import D, times
from multiprocessing import Pool

cv.setNumThreads(1)


def project(im):
    pts = [
        (x + (w - 1) / 2, y + (h - 1) / 2)
        for x, y, w, h in centers(cv.inRange(im, (151, 155, 0), (255, 255, 110)))
        if 6 <= w <= 14 and 6 <= h <= 14
    ]
    if len(pts) == 4:
        a = np.array(sorted(pts, key=lambda a: a[1])).reshape(2, 2, 2)
        a = np.array([sorted(g, key=lambda v: v[0]) for g in a]).reshape(4, 2)
        if min(a[1, 0] - a[0, 0], a[3, 0] - a[2, 0]) >= 110:
            return dlt(a, np.array([[61, 0], [83, 0], [61, 50], [83, 50]])), 1
    # template family calibrated to the synthetic camera height and perspective
    white = im.min(2) > 205
    lane = cv.inRange(im, (80, 104, 132), (111, 140, 171))[111:168]
    x = np.where(lane.sum(0) > 5000)[0]
    if len(x) < 28:
        return None, 0
    edge = x[0] - 3
    pts = []
    target = []
    for y, Y in [(43, 0), (228, 50)]:
        line = np.where(white[y - 1 : y + 2].any(0))[0]
        if len(line) < 130:
            continue
        if line[0] > 2:
            pts.append([line[0], y])
            target.append([47, Y])
        if line[-1] < 477:
            pts.append([line[-1], y])
            target.append([94, Y])
    # detect 75 ft vertical free throw line at top and bottom of key
    for y, Y in [(110, 17), (169, 33)]:
        line = np.where(white[y - 2 : y + 3].any(0))[0]
        line = line[line > edge - 20]
        if len(line) > 30:
            pts.append([line[0] + 1, y])
            target.append([75, Y])
    if len(pts) < 3:
        return None, 0
    A = np.c_[np.array(target), np.ones(len(pts))]
    if np.linalg.matrix_rank(A) < 3:
        return None, 0
    scale, shear, bias = np.linalg.lstsq(
        A, np.array(pts)[:, 0] * (1 + 0.002 * A[:, 1]), rcond=None
    )[0]
    if not 7 < scale < 13 or abs(shear) > 2:
        return None, 0
    return np.linalg.inv([[scale, shear, bias], [0, 4.15, 43], [0, 0.002, 1]]), 2


def detect(data):
    im = image(data)
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    H, mode = project(im)
    out = np.full((14, 18), np.nan, "f")
    if H is None:
        return out, gray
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
        return out, gray
    b = np.array(rows)
    xy = warp(H, b[:, 1:3])
    out[: len(b), :13] = np.c_[b, xy][:14]
    out[:, 13] = mode
    balls = [
        (x + w / 2 + 9, y + h / 2 + 13)
        for x, y, w, h in centers(cv.inRange(im, (0, 65, 188), (83, 163, 255)))
        if 4 <= w <= 11 and 4 <= h <= 11
    ]
    if len(balls) == 1:
        out[0, 14:16] = warp(H, np.array(balls))
    return out, gray


def read(i):
    with (D / f"f{i}").open("rb") as f:
        for t in times:
            yield f.read(int.from_bytes(f.read(4), "little"))


def batch(item):
    i, digest = item
    assert hashlib.sha256((D / f"f{i}").read_bytes()).hexdigest() == digest
    result = []
    cost = []
    prev = None
    for t, data in zip(times, read(i)):
        st = time.process_time()
        a, g = detect(data)
        mid = time.process_time()
        if t % 2 == 0:
            ok = np.isfinite(a[:, 0])
            if prev is not None and ok.any():
                pts = a[ok, 1:3].copy() - np.array([0, 18], "f")
                match, status, err = cv.calcOpticalFlowPyrLK(
                    g, prev, pts, None, winSize=(13, 13), maxLevel=2
                )
                valid = (status[:, 0] > 0) & (err[:, 0] < 22)
                a[np.where(ok)[0][valid], 16:] = match[valid] + [0, 18]
            prev = g
        cost.append([mid - st, time.process_time() - mid])
        result.append(a)
    np.save(D / f"p{i}", np.stack(result))
    return cost


if __name__ == "__main__":
    digests = json.loads(Path("evidence/frames.json").read_text())
    with Pool(6) as pool:
        cost = pool.map(batch, enumerate(digests))
    np.save(D / "cost.npy", cost)
