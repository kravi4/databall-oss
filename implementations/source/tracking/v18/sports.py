"""Pool SportsMOT basketball boxes from two partial train.tar regions. No frame export."""

import os
import re
import tarfile
from pathlib import Path
import numpy as np
import cv2

D = Path(os.environ["D"])
cv2.setNumThreads(1)


def pool(images):
    x = np.array(images, dtype="f4").transpose(0, 3, 1, 2)
    z = x[:, :, :, 7:25].reshape(len(x), 3, 8, -1)
    gray = x.mean(1)
    v = [f(z, axis=3).reshape(len(x), 24) for f in (np.mean, np.std, np.max, np.min)]
    for axis in (2, 1):
        diff = abs(np.diff(gray, axis=axis))
        h, w = diff.shape[1:]
        v.append(
            np.stack(
                [
                    diff[
                        :,
                        k * h // 8 : ((k + 1) * h + 7) // 8,
                        j * w // 2 : ((j + 1) * w + 1) // 2,
                    ].mean((1, 2))
                    for k in range(8)
                    for j in range(2)
                ],
                1,
            )
        )
    return np.concatenate(v, 1).round().astype("u1")


def load(start, key):
    data = b"".join((D / str(i)).read_bytes() for i in range(start, start + 60, 6))
    files = {}
    for m in re.finditer(
        b"train/" + key.encode() + rb"/(gt/gt.txt|img1/[0-9]+.jpg)\x00", data
    ):
        p = m.start()
        t = tarfile.TarInfo.frombuf(data[p : p + 512], "utf8", "strict")
        if p + 512 + t.size <= len(data):
            files[t.name.split("/")[-1]] = data[p + 512 : p + 512 + t.size]
    print(key, len(files), "gt.txt" in files, flush=True)
    gt = np.array(
        [
            list(map(float, s.split(",")[:6]))
            for s in files["gt.txt"].decode().splitlines()
            if s.strip()
        ]
    )
    images = []
    meta = []
    for frame in sorted(files):
        if not frame.endswith("jpg"):
            continue
        i = int(frame[:-4])
        im = cv2.imdecode(np.frombuffer(files[frame], np.uint8), 1)
        H, W = im.shape[:2]
        boxes = gt[gt[:, 0] == i]
        for _, n, x, y, w, h in boxes:
            if h < 32 or w < 8:
                continue
            for dx in [0, 1.75]:
                xx = x + dx * w
                if dx and any(
                    max(0, min(xx + w, a + b) - max(xx, a))
                    * max(0, min(y + h, c + d) - max(y, c))
                    > 0.08 * w * h
                    for _, _, a, c, b, d in boxes
                ):
                    continue
                a, b = max(0, round(xx)), min(W, round(xx + w))
                c, d = max(0, round(y)), min(H, round(y + h))
                if b - a < 6 or d - c < 25:
                    continue
                images.append(cv2.resize(im[c:d, a:b], (32, 64)))
                meta.append([i, int(n) if dx == 0 else -1])
    print(key, len(meta), sum(n >= 0 for _, n in meta), flush=True)
    np.savez_compressed("sports/" + key + ".npz", ix=np.array(meta), app=pool(images))


if __name__ == "__main__":
    for i, k in [(327, "v_2j7kLB-vEEk_c005"), (1027, "v_4LXTUim5anY_c012")]:
        load(i, k)
