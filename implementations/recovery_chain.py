# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "opencv-python-headless==4.14.0.94", "torch==2.16.0"]
# [tool.uv.sources]
# torch = [{ index = "torch-cpu", marker = "sys_platform == 'linux'" }]
# [[tool.uv.index]]
# name = "torch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Train Study 055 on Study 054 and optionally run the large held-out film benchmark."""

import argparse, os, json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from native import ROOT, sha, check
from cascade import lock
import camera_chain, worlds


def run(root, inputs, full):
    check(
        __debug__ and not root.exists() and ROOT.parent not in root.parents,
        "fresh external path",
    )
    root.mkdir(mode=0o700)
    parent = root / "parent"
    camera_chain.run(parent, inputs)
    base = parent / "foundation"
    dest = root / "foundation/sprint26"
    (dest / "evidence").mkdir(parents=True)
    scripts = []
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, k = row.split("  ", 1)
        if k.startswith(
            (
                "source/foundation/sprint26/",
                "source/foundation/sprint25/",
                "source/foundation/sprint24/",
                "source/tracking/v27/geometry21.py",
            )
        ) and k.endswith(".py"):
            check(sha(ROOT / k) == h, k)
            p = root / Path(k).relative_to("source")
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / k, p)
            scripts.append(p)
    prev = base / "sprint25"
    env = dict(
        os.environ,
        Z=str(base / "sprint24"),
        V25=str(prev),
        D26=str(dest),
        PYTHONPATH="",
    )

    def job(*args):
        print(*args, flush=True)
        with (dest / "run.log").open("a") as log:
            subprocess.run(
                [sys.executable, "-Bu", *args],
                cwd=dest,
                env=env,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    lock(
        dest,
        scripts + [prev / k for k in ("M.npz", "pixels.npy", "rows.npz", "ridge.npy")],
        "design.sha256",
    )
    job("learn.py")
    job("track.py")
    job("bench.py", "check")
    models = [dest / f"net{i}.pt" for i in (17, 27, 41)] + [dest / "policy.npy"]
    if full:
        if inputs:
            with np.load(inputs / "055/panel.npz", allow_pickle=False) as z:
                panel = dict(z)
            worlds.validate(panel, json.loads(worlds.SCHEMA.read_text())["055"])
            check(
                np.array_equal(panel["times"], np.unique(np.r_[0:401:2, 0:401:5]))
                and np.array_equal(panel["grid"], np.arange(3, 401, 10)),
                "time grid",
            )
            check(
                (panel["ids"][:, 0] != panel["ids"][:, 1]).all(),
                "duplicate pair member",
            )
            with np.load(prev / "M.npz") as z:
                earlier = {v.tobytes() for v in z["x"].astype(float)}
            check(
                not any(v[5::5].astype(float).tobytes() in earlier for v in panel["x"]),
                "reused development trajectory",
            )
            np.save(dest / "N.npy", panel.pop("x"))
            np.savez(dest / "group.npz", **panel)
            (dest / "evidence/seal.json").write_text(
                json.dumps({k: sha(dest / k) for k in ("N.npy", "group.npz")})
            )
        else:
            job("sim26.py", "seal")
        lock(dest, models + [dest / "evidence/seal.json"], "lock.sha256")
        job("sim26.py", "render")
        job("pixels.py")
        lock(
            dest,
            [dest / "evidence/frames.json", dest / "cost.npy"]
            + [dest / f"p{i}.npy" for i in range(1200)],
            "pixel.sha256",
        )
        job("score.py")
        check((dest / "evidence/results.json").is_file(), "missing evaluation")
    (root / "manifest.json").write_text(
        json.dumps(
            dict(
                runner=sha(Path(__file__)),
                synthetic=inputs is None,
                heldout=full,
                models={p.name: sha(p) for p in models},
            ),
            indent=2,
        )
    )
    (root / "SHA256SUMS").write_text(
        "".join(
            f"{sha(p)}  {p.relative_to(root)}\n"
            for p in sorted(root.rglob("*"))
            if p.is_file()
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    run(args.out.resolve(), args.inputs, args.full)
