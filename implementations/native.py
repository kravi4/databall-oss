# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pandas==2.2.3", "scipy==1.17.0", "torch==2.16.0", "scikit-learn==1.8.0"]
# [tool.uv.sources]
# torch = [{ index = "torch-cpu", marker = "sys_platform == 'linux'" }]
# [[tool.uv.index]]
# name = "torch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Run original study jobs with fresh, local inputs and immutable source files."""

import argparse
import arena_inputs
import platform
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source/foundation"
COUNTS = {40: [5000, 1000, 1000], 41: [6000, 1200, 1200]}
STEPS = {
    40: "model refit test eval11 report challenge",
    41: "assignment learn refits checks run results follow extra",
    42: "refit paths expand model13 dev evaluate stress more adapt ensemble",
    70: "stress",
}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def supplied(p, dest, n, seen):
    for i, count in enumerate(COUNTS[n]):
        file = p / f"d{i}.npz"
        with np.load(file, allow_pickle=False) as data:
            x = data["x"]
            check(
                x.shape == (count, 40, 11, 2)
                and x.dtype == np.float32
                and np.isfinite(x).all(),
                f"invalid coordinates {file.name}",
            )
            for t in x.transpose(0, 2, 1, 3).reshape(-1, 40, 2):
                key = hashlib.sha256(t.tobytes()).digest()
                check(key not in seen, "repeated trajectory")
                seen.add(key)
            arrays = dict(x=x, seeds=np.arange(count))
            if n == 41:
                marks = data["marks"]
                check(
                    marks.shape == (count, 40, 5)
                    and marks.dtype.kind in "iu"
                    and np.isin(marks, range(6)).all(),
                    "invalid assignment labels",
                )
                arrays["marks"] = marks
            np.savez(dest / file.name, **arrays)


def comparison(stage, evidence):
    def read(key):
        return json.loads((evidence / (key + ".json")).read_text())

    if stage == 39:
        z = read("results")["test"]
        values = [
            ("JEPA masked", z[0]["metrics"]["JEPA"]["rmse"], 10.471),
            ("JEPA forecast", z[1]["metrics"]["JEPA"]["rmse"], 5.530),
        ]
    elif stage == 40:
        z = read("summary")["0"]
        values = [
            ("frozen", z["frozen"][0], 14.543),
            ("ABCDEF", z["ABCDEF"][0], 11.714),
        ]
    elif stage == 42:
        z = read("panel3")
        values = [
            ("temporal", z["temporal"][0], 3.546),
            ("ABCDEF", z["ABCDEF"][0], 4.277),
        ]
    else:
        z = read("follow")
        values = [
            (k, z[k][0], v)
            for k, v in zip(
                ["ten", "eleven", "D", "full", "temporal"],
                [15.271, 17.730, 18.483, 5.712, 3.597],
            )
        ]
    return [
        dict(
            study=stage,
            method=k,
            rmse_ft=x,
            reported_ft=y,
            rounded_match=round(x, 3) == y,
        )
        for k, x, y in values
    ]


def run(n, work, inputs=None):
    check(__debug__ and not os.environ.get("PYTHONOPTIMIZE"), "assertions required")
    check(
        ROOT.parent not in work.parents and not work.exists(),
        "choose new output outside checkout",
    )
    locks = {
        k: v
        for v, k in (
            s.split("  ") for s in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
    }
    for k, v in locks.items():
        if k.startswith("source/foundation/"):
            check(sha(ROOT / k) == v, k)
    seq = [70] if n == 70 else list(range(39, n + 1))
    files = []
    if inputs:
        for j in seq:
            if j == 42:
                files.extend(inputs / "042" / name for name in arena_inputs.FILES)
                continue
            files.extend(
                [inputs / f"{j:03}" / f"d{i}.npz" for i in range(3)]
                if j in COUNTS
                else [inputs / ("039.csv" if j == 39 else "070.npz")]
            )
        check(
            all(p.is_file() and not p.is_symlink() for p in files),
            "missing input, see native.md",
        )
    work.mkdir(mode=0o700)
    manifest = dict(
        request=n,
        runner=sha(Path(__file__)),
        mode="own" if inputs else "synthetic",
        archive=sha(ROOT / "SHA256SUMS"),
        python=sys.version.split()[0],
        numpy=np.__version__,
        inputs={str(p.relative_to(inputs)): sha(p) for p in files},
        jobs=[],
    )
    if n != 70:
        import torch

        manifest.update(
            torch=str(torch.__version__),
            machine=platform.machine(),
            os=platform.system(),
        )
        if np.__version__ != "2.5.5" or torch.__version__.split("+")[0] != "2.16.0":
            print(
                "Runtime differs from the archive. Check numerical agreement separately.",
                file=sys.stderr,
            )
    seen = set()
    for j in seq:
        index = 35 if j == 70 else j - 29
        folder = work / f"foundation/sprint{index}"
        (folder / "evidence").mkdir(parents=True)
        arr = work / f"var/foundation{index}"
        arr.mkdir(parents=True)
        src = SRC / f"sprint{index}"
        env = dict(
            os.environ,
            W=str(arr),
            O=str(work / "var/foundation10"),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        env.pop("PYTHONPATH", None)

        if j == 42:
            # Sprint 13 imports ../sprint12 relative to the isolated work tree.
            for prev in range(10, 13):
                for f in (SRC / f"sprint{prev}").glob("*.py"):
                    check(
                        str(f.relative_to(ROOT)) in locks, "unexpected archive module"
                    )
                    shutil.copyfile(f, folder.parent / f"sprint{prev}" / f.name)
            env.update(W=str(arr.parent / "foundation12"), R=str(arr))

        def job(name, *args):
            print(f"{j:03}", name, *args, flush=True)
            with (folder / "run.log").open("a") as log:
                subprocess.run(
                    [sys.executable, "-Bu", str(src / f"{name}.py"), *args],
                    cwd=folder,
                    env=dict(env, W=str(arr)) if j == 42 and name == "refit" else env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            manifest["jobs"].append([j, name, *args])

        if j == 39:
            if inputs:
                from replay39 import prepare

                (work / "var/evidence").mkdir()
                prepare(inputs / "039.csv", src, arr)
                shutil.move(work / "var/evidence/inputs.json", folder / "evidence")
                for k in range(3):
                    with np.load(arr / f"{k}.npz") as data:
                        for play in data["x"]:
                            seen.update(
                                hashlib.sha256(t.tobytes()).digest()
                                for t in play.transpose(1, 0, 2)
                            )
            else:
                job("sim")
            job("pilot")
            job("score")
            continue
        if j == 42:
            if inputs:
                arena_inputs.supply(inputs / "042", arr, seen)
            else:
                job("arena")
                job("rotation")
        elif j == 70:
            from native_stress import write

            write(work, inputs / "070.npz" if inputs else None)
        else:
            if j == 41:
                shutil.copyfile(
                    SRC / "sprint11/refit.py", folder.parent / "sprint11/refit.py"
                )
            if inputs:
                supplied(inputs / f"{j:03}", arr, j, seen)
            else:
                job("gen" if j == 40 else "generate")
        for name in STEPS[j].split():
            if j == 42 and inputs and name == "more":
                continue
            if name in ("results", "evaluate"):
                job(name, "--lock")
            job(name)
    if not inputs and n != 70:
        anchors = [
            r
            for j in seq
            for r in comparison(j, work / f"foundation/sprint{j - 29}/evidence")
        ]
        (work / "anchor-comparison.json").write_text(json.dumps(anchors, indent=2))
        print(
            "Rounded RMSE disagreements:",
            [r for r in anchors if not r["rounded_match"]],
        )
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (work / "SHA256SUMS").write_text(
        "".join(
            f"{sha(p)}  {p.relative_to(work)}\n"
            for p in sorted(work.rglob("*"))
            if p.is_file()
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", type=int, choices=[39, 40, 41, 42, 70])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    run(args.id, args.out.resolve(), args.inputs)
