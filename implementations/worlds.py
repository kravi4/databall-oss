# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "opencv-python-headless>=4.13,<5"]
# ///
"""Rebuild archived evaluation populations and render deterministic frame samples."""

import argparse, hashlib, json, os, runpy, subprocess, sys
from pathlib import Path
import numpy as np
from native import ROOT, SRC, check, sha

STUDIES = [*range(44, 61), 62, 66, 67]
FILES = "holdout arena16 sealed17 sealed18 sealed19 sealed20 sealed21 seal sim23 sim24 sim25 sim26 sim sim panel stimulus arena scene scene scene".split()
STAGES = dict(
    zip(STUDIES, zip([*range(15, 28), 27, *range(29, 35)], FILES), strict=True)
)
NAMES = "sealed D E F G H I J K L".split()
SCHEMA = ROOT / "world_shapes.json"


def validate(z, spec):
    check("x" in z and set(z) == set(spec), "wrong population fields")
    for k, x in z.items():
        check(
            list(x.shape) == spec[k][0]
            and x.dtype.str == spec[k][1]
            and np.isfinite(x).all(),
            k,
        )
    x = z["x"]
    check(x.ndim == 4 and x.shape[-2:] == (11, 2), "ten players plus ball")
    check(
        len({hashlib.sha256(a.tobytes()).digest() for a in x}) == len(x),
        "duplicate play",
    )
    check((x >= 0).all() and (x <= [94, 50]).all(), "off court")
    for key in ("ids", "j"):
        if key in z:
            check(np.isin(z[key], range(10)).all(), "invalid slot")
    if "grid" in z:
        check(not np.intersect1d(z["grid"], z["times"]).size, "query exposed")


def run(ids, root, inputs):
    check(
        __debug__ and ROOT.parent not in root.parents and not root.exists(),
        "new external output required",
    )
    root.mkdir(mode=0o700)
    locks = {
        k: v
        for v, k in (
            r.split("  ") for r in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
    }
    specs = json.loads(SCHEMA.read_text())
    for i in ids:
        n, stem = STAGES[i]
        key = f"{i:03}"
        print(key, flush=True)
        path = SRC / f"sprint{n}" / (stem + ".py")
        check(sha(path) == locks[str(path.relative_to(ROOT))], stem)
        here = root / key
        here.mkdir()
        (here / "evidence").mkdir()
        env = {k: str(here) for k in ("D27", "D26", "V25", f"D{n}")}
        os.environ.update(env)
        if inputs:
            data = inputs / key / "panel.npz"
            check(data.is_file() and not data.is_symlink(), "missing panel")
        elif n < 25:
            env["UVJKLMNOQZ"[n - 15]] = str(here)
            subprocess.run(
                [sys.executable, "-IB", str(path)],
                cwd=here,
                env=dict(os.environ, **env),
                check=True,
            )
            data = here / (NAMES[n - 15] + ".npz")
        if n >= 25:
            module = runpy.run_path(str(path))
        if inputs or n < 25:
            with np.load(data, allow_pickle=False) as a:
                z = dict(a)
        else:
            z = module["generate"]()
        schema = {k: [list(a.shape), a.dtype.str] for k, a in z.items()}
        (here / "schema.json").write_text(json.dumps(schema))
        validate(z, specs[key])
        if not inputs:
            if n < 25:
                data.rename(here / "panel.npz")
            else:
                np.savez(here / "panel.npz", **z)
        result = dict(
            inputs="own" if inputs else "simulator",
            code=sha(path),
            population={
                k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in z.items()
            },
        )
        x = z["x"]
        if n >= 25:
            import cv2

            if n >= 26:
                for field in ("times", "grid"):
                    check(
                        np.array_equal(z[field], module[field]), "camera clock mismatch"
                    )
            frames = []
            for case in (0, 600, 1199):
                if n == 25:
                    samples = module["frames"](z, case)
                else:
                    times = z["times"]
                    samples = [
                        module["render"](
                            x[case, t + (0 if n == 26 else 50)], case, t / 25
                        )
                        for t in times
                    ]
                for tick, jpg in enumerate(samples):
                    frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    check(frame is not None, "invalid camera frame")
                    frames.append(hashlib.sha256(jpg).hexdigest())
                    if tick == 0:
                        (here / f"sample-{case}.jpg").write_bytes(jpg)
            result.update(
                frames=len(frames),
                sequence=hashlib.sha256("".join(frames).encode()).hexdigest(),
            )
        (here / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True))
        del x, z
    (root / "SHA256SUMS").write_text(
        "".join(
            f"{sha(p)}  {p.relative_to(root)}\n"
            for p in sorted(root.rglob("*"))
            if p.is_file()
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=["all"] + [f"{i:03}" for i in STUDIES])
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(STUDIES if a.study == "all" else [int(a.study)], a.out.resolve(), a.inputs)
