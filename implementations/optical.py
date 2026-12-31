# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0", "torch==2.8.0", "scikit-learn==1.8.0"]
# [tool.uv.sources]
# torch = [{ index = "torch-cpu", marker = "sys_platform == 'linux'" }]
# [[tool.uv.index]]
# name = "torch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Run the archived optical trajectory and image training jobs in isolation."""

import argparse, csv, gzip, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
from native import sha, check, ROOT

SPLITS = ["train", "cal", "test"]
NAMES = ["trajectories.npz", "images.npz"]


def fixtures(out):
    r = np.random.default_rng(22024)
    split = ["train"] * 3 + ["cal", "test"]
    t = np.arange(245)[None, :, None, None]
    xy = r.uniform([10, 10], [84, 40], (5, 1, 10, 2)) + 7 * np.sin(
        t * r.uniform(0.02, 0.09, (5, 1, 10, 2)) + r.random((5, 1, 10, 2)) * 5
    )
    np.savez(out / NAMES[0], xy=xy.astype("f"), split=split)
    imgs = r.integers(20, 50, (24, 128, 224, 3), dtype=np.uint8)
    labels = []
    landmarks = []
    for image in imgs:
        boxes = []
        for j in range(5):
            x, y = r.integers([0, 0], [210, 105])
            image[y : y + 18, x : x + 9] = [200, 110, 10]
            boxes.append([3, x / 224, y / 128, (x + 9) / 224, (y + 18) / 128])
        labels.append(boxes)
        pts = []
        for j in range(48):
            x, y = (
                14 + 27 * (j % 8) + r.integers(-4, 5),
                12 + 20 * (j // 8) + r.integers(-3, 4),
            )
            image[y : y + 2, x : x + 2] = 255
            pts.append([x / 224, y / 128, 2])
        landmarks.append(pts)
    np.savez(
        out / NAMES[1],
        images=imgs,
        boxes=labels,
        landmarks=landmarks,
        split=["train"] * 16 + ["cal"] * 4 + ["test"] * 4,
    )


def membership(rows, splits):
    check(
        len(rows) == len(splits) and set(splits) == set(SPLITS),
        "require train/cal/test",
    )
    check(
        len({hashlib.sha256(x.tobytes()).digest() for x in rows}) == len(rows),
        "duplicate sample",
    )


def tracks(out, file):
    with np.load(file, allow_pickle=False) as a:
        xy, splits = a["xy"], a["split"]
    membership(xy, splits)
    check(
        xy.ndim == 4
        and xy.shape[2:] == (10, 2)
        and 130 <= xy.shape[1] <= 3600
        and np.isfinite(xy).all(),
        "expected continuous 5 Hz ten-player tracks",
    )
    with (out / "optical/split.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "source", "split"])
        for i, (x, mode) in enumerate(zip(xy, splits)):
            key = f"obsXX{i:06}"
            w.writerow([key, "local", mode])
            clock = np.arange(len(x)) * 200
            time = np.stack([720000 - clock, clock], axis=1)
            starts = np.arange(0, len(x) - 55, 5)[:, None] + np.arange(56)
            np.savez(out / "optical" / (key + ".npz"), time=time[starts], xy=x[starts])
    # V19 reserves exactly the last two files. Concatenate only within a split.
    for k, mode in enumerate(SPLITS):
        rows = []
        for i, x in enumerate(xy[splits == mode]):
            for frame, points in enumerate(x):
                rows.append(
                    [
                        i,
                        720000 - frame * 200,
                        frame * 200,
                        {
                            str(j): [float(a), float(b), j // 5]
                            for j, (a, b) in enumerate(points)
                        },
                    ]
                )
        with gzip.open(out / f"{k}.traj.gz", "wt") as stream:
            json.dump(rows, stream)


def images(out, file):
    with np.load(file, allow_pickle=False) as a:
        x, b, l, s = a["images"], a["boxes"], a["landmarks"], a["split"]
    membership(x, s)
    check(x.dtype == np.uint8 and x.shape[1:] == (128, 224, 3), "invalid RGB")
    check(
        b.shape[0] == len(x)
        and b.ndim == 3
        and b.shape[2] == 5
        and l.shape == (len(x), 48, 3),
        "invalid annotations",
    )
    check(
        np.isin(b[:, :, 0], range(10)).all() and np.isin(l[:, :, 2], [0, 1, 2]).all(),
        "invalid classes",
    )
    for coords in [b[:, :, 1:], l[:, :, :2]]:
        check(((coords >= 0) & (coords <= 1)).all(), "normalized coordinates required")
    check(
        ((b[:, :, 3:] > b[:, :, 1:3]).all(2) | (b[:, :, 0] == 0)).all(), "invalid box"
    )
    for v in SPLITS:
        check(
            (b[s == v, :, 0] >= 3).any() and (l[s == v, :, 2] == 2).any(), "empty split"
        )
    for k, data in enumerate([b, l]):
        np.save(out / f"audit/x{k}.npy", x)
        (out / f"manifests/y{k}.json").write_text(
            json.dumps(
                [
                    [str(v), str(i), row.tolist(), 0]
                    for i, (v, row) in enumerate(zip(s, data))
                ]
            )
        )


def run(out, inputs):
    check(
        __debug__
        and not os.environ.get("PYTHONOPTIMIZE")
        and ROOT.parent not in out.parents
        and not out.exists(),
        "fresh external output required",
    )
    out.mkdir(mode=0o700)
    for name in ("audit", "manifests", "results", "weights", "optical"):
        (out / name).mkdir()
    if not inputs:
        fixtures(out)
    files = [(inputs or out) / name for name in NAMES]
    tracks(out, files[0])
    images(out, files[1])
    lock = {
        k: v
        for v, k in (
            s.split("  ") for s in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
    }
    for key, digest in lock.items():
        if key.startswith("source/tracking/"):
            check(sha(ROOT / key) == digest, key)
    jobs = ["v19/motion19", "v22/graph22", "v23/robust23", "v24/learn24", "v24/score24"]
    for name in jobs:
        src = ROOT / "source/tracking" / (name + ".py")
        if name == "v24/learn24":
            # Match Linux on Apple hardware. MPS fails on non-contiguous gradients.
            code = src.read_text()
            selector = "'mps' if T.backends.mps.is_available() else 'cpu'"
            check(code.count(selector) == 1, "unexpected device selector")
            src = out / "cpu_pixels.py"
            src.write_text(code.replace(selector, "'cpu'"))
        if name == "v24/score24":
            # The final flow-throughput diagnostic requires a separate 901-frame feed.
            prefix, sep, _ = src.read_text().partition(
                "n=json.load(open('results/native.json'))"
            )
            check(sep and "dump('landmark24'" in prefix, "unexpected scorer")
            src = out / "score_pixels.py"
            src.write_text(prefix)
        print(name, flush=True)
        with (out / "jobs.log").open("a") as f:
            subprocess.run(
                [sys.executable, "-Bu", str(src)],
                cwd=out,
                env=dict(os.environ, D=str(out), PYTHONPATH=""),
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
    for f in (out / "results").glob("*.csv"):
        check(
            len(f.read_text().splitlines()) >= 2
            and ",nan" not in f.read_text().lower(),
            f.name,
        )
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                jobs=jobs,
                synthetic=inputs is None,
                inputs={p.name: sha(p) for p in files},
                runner=sha(Path(__file__)),
                archive=sha(ROOT / "SHA256SUMS"),
            ),
            indent=2,
        )
    )
    (out / "SHA256SUMS").write_text(
        "".join(
            f"{sha(p)}  {p.relative_to(out)}\n"
            for p in sorted(out.rglob("*"))
            if p.is_file()
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    run(a.out.resolve(), a.inputs)
