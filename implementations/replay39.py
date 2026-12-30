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
"""Rebuild Study 039 in a fresh local output directory."""

from pathlib import Path
import argparse
import os
import subprocess
import sys


def prepare(file, src, cache):
    """Convert complete 5 Hz tracks into both archived observation designs."""
    import hashlib
    import json
    import numpy as np
    from train import read
    from train_motion import plays
    from replay_stats import check, require

    sys.path.insert(0, str(src))
    from sim import mask, observe

    raw = file.read_bytes()
    g = read(raw, plays())
    check(g, "play frame slot", "frame slot x y")
    labels = ["train", "validation", "test"]
    require(set(g.split) == set(labels), "train, validation and test required")
    require(g.groupby("play").split.nunique().eq(1).all(), "split play")
    require(
        g.frame.isin(range(40)).all()
        and g.slot.isin(range(11)).all()
        and not g.duplicated(["play", "frame", "slot"]).any(),
        "invalid indices",
    )
    require(
        g.groupby("play").size().eq(440).all()
        and g.groupby("play").scenario.nunique().eq(1).all(),
        "incomplete plays",
    )
    seen = set()
    stats = {"input_sha256": hashlib.sha256(raw).hexdigest()}
    for i, label in enumerate(labels):
        a = g[g.split == label].sort_values(["play", "frame", "slot"])
        parts = [v for _, v in a.groupby("scenario")]
        require(
            len(parts) == 2 and len(parts[0]) == len(parts[1]),
            "two equally sized scenarios per partition",
        )
        x = np.stack(
            [v[["x", "y"]].to_numpy("f").reshape(-1, 40, 11, 2) for v in parts], 1
        ).reshape(-1, 40, 11, 2)
        require(np.isfinite(x).all(), "nonfinite tracks")
        for u in x:
            key = hashlib.sha256(u.tobytes()).digest()
            require(key not in seen, "duplicate play")
            seen.add(key)
        ys = [
            [observe(u, mask(u, 10000 * (i + 1) + j, f), f) for j, u in enumerate(x)]
            for f in (False, True)
        ]
        np.savez_compressed(cache / f"{i}.npz", x=x, observed=ys)
        stats[label] = dict(
            n=len(x),
            scenario_order=sorted(a.scenario.unique()),
            plays=np.stack([v.play.unique() for v in parts], 1).ravel().tolist(),
        )
    (cache.parent / "evidence" / "inputs.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--train",
        action="store_true",
        help="also fit all nine networks and score validation and test sets with PyTorch",
    )
    parser.add_argument(
        "--inputs", type=Path, help="039 CSV with train, validation and test"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions required")
    if Path(__file__).resolve().parents[1] in args.directory.resolve().parents:
        parser.error("choose output outside the checkout")
    src = Path(__file__).resolve().parent / "source/foundation/sprint10"
    work = args.directory.resolve()
    work.mkdir()
    (work / "evidence").mkdir()
    cache = work / "arrays"
    cache.mkdir()
    if args.inputs:
        prepare(args.inputs, src, cache)
    for job in ([] if args.inputs else ["sim"]) + (
        ["pilot", "score"] if args.train else []
    ):
        subprocess.run(
            [sys.executable, "-B", str(src / (job + ".py"))],
            cwd=work,
            env=dict(os.environ, O=str(cache)),
            check=True,
        )
