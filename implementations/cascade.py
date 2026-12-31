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
"""Continue the synthetic world-model experiments through a selected evaluation."""

from pathlib import Path
import os, argparse, subprocess, sys, shutil, json
import numpy as np
from native import ROOT, SRC, sha, check
import native, worlds

KEYS = "WRTUVJKLMNOQZ"
PANEL = {
    "fit": 4200,
    "val": 600,
    "original": 1200,
    "hard": 400,
    "follow": 1200,
    "trainB": 1800,
    "valB": 400,
    "transfer": 600,
    "zone": 300,
}


def fits(name):
    return [f"{name} {seed}" for seed in [17, 27, 41]]


PLAN = {
    14: [
        "refits",
        "diffuse",
        "expert",
        "longfit",
        "assoc",
        "route",
        "cache",
        "score14",
        "identity",
        "followcache",
        "finaltest",
    ],
    15: ["train15", "bench15 policy", "verify15", "bench15 sources", "bench15 seal"],
    16: [
        *fits("learn16"),
        "predict16",
        "bench16 smoke",
        "bench16 source",
        "bench16 final",
    ],
    17: [
        "plays17",
        *fits("fit17"),
        "test17",
        "bench17 smoke",
        "bench17 source",
        "bench17 final",
    ],
    18: [*fits("fit18"), "test18", "bench18 smoke", "bench18 source", "bench18 final"],
    19: [*fits("model19"), "verify19", "mirror", "bench19 source", "bench19 final"],
    20: [*fits("learn20"), "route20", "verify20", "bench20 source", "bench20 final"],
    21: [
        *fits("learn21"),
        "identity21",
        "route21",
        "verify21",
        "bench21 source",
        "bench21 final",
    ],
    22: ["fit22 dev", "eval22 smoke", "eval22 final"],
    23: ["learn23", "tests23", "bench23 smoke", "bench23 final"],
    24: ["check24", "sweep24 final", "analysis24"],
}


def read43(folder):
    seen = set()
    for name, count in PANEL.items():
        f = folder / (name + ".npy")
        check(not f.is_symlink(), name)
        x = np.load(f, allow_pickle=False, mmap_mode="r")
        shape = (
            (count, 40, 11, 2)
            if name in ("fit", "val", "original", "hard", "follow")
            else (count, 4, 40, 11, 2)
        )
        check(
            x.shape == shape
            and x.dtype == np.float32
            and (x >= 0).all()
            and (x <= [94, 50]).all(),
            name,
        )
        native.arena_inputs.tracks(x.reshape(-1, 40, 11, 2), x.size // 880, seen)


def lock(cwd, files, dest):
    rows = [f"{sha(p)}  {os.path.relpath(p, cwd)}\n" for p in sorted(set(files))]
    check(bool(rows), "empty lock")
    (cwd / "evidence" / dest).write_text("".join(rows))


def run(stop, root, inputs):
    check(
        not root.exists() and ROOT.parent not in root.parents and __debug__,
        "fresh external output required",
    )
    check(shutil.which("shasum"), "install shasum for archive integrity checks")
    if inputs:
        read43(inputs / "043")
        specs = json.loads(worlds.SCHEMA.read_text())
        for i in range(44, stop + 1):
            k = f"{i:03}"
            with np.load(inputs / k / "panel.npz", allow_pickle=False) as z:
                worlds.validate(dict(z), specs[k])
    root.mkdir(mode=0o700)
    work = root / "parent"
    native.run(42, work, inputs)
    # Keep the parent and its checksums unchanged. Stage only verified source.
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH="",
        O=str(work / "var/foundation10"),
    )
    checks = {
        k: h
        for h, k in (
            s.split("  ") for s in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
    }
    scripts = []
    for n in range(10, stop - 28):
        cwd = root / f"sprint{n}"
        cwd.mkdir()
        (cwd / "evidence").mkdir()
        for p in sorted((SRC / cwd.name).glob("*.py")):
            check(sha(p) == checks[str(p.relative_to(ROOT))], p.name)
            scripts.append(Path(shutil.copyfile(p, cwd / p.name)))
        if n < 12:
            continue
        folder = (work / "var" if n < 14 else root) / f"foundation{n}"
        env[KEYS[n - 12]] = str(folder)
        if n < 14:
            continue
        folder.mkdir()

        def job(command):
            print(cwd.name, command, flush=True)
            name, *args = command.split()
            argv = (
                ["-c", "from assoc import makecase;makecase('follow',0)"]
                if name == "followcache"
                else [name + ".py", *args]
            )
            with (cwd / "run.log").open("a") as log:
                subprocess.run(
                    [sys.executable, "-Bu", *argv],
                    cwd=cwd,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            with (root / "completed.jsonl").open("a") as journal:
                journal.write(json.dumps([n + 29, command]) + "\n")

        if n == 14:
            if inputs:
                for name in PANEL:
                    shutil.copyfile(
                        inputs / "043" / (name + ".npy"), folder / (name + ".npy")
                    )
            else:
                for name in ("primary", "independent", "fresh"):
                    job(name)
            read43(folder)
        else:
            panel = folder / (worlds.NAMES[n - 15] + ".npz")
            if not inputs:
                job(worlds.FILES[n - 15])
            else:
                shutil.copyfile(inputs / f"{n + 29:03}" / "panel.npz", panel)
                seal = {"sha256" if n == 15 else "sha": sha(panel)}
                with np.load(panel, allow_pickle=False) as z:
                    if n <= 21:
                        seal["masks" if n == 15 else "mask"] = z[
                            "ids" if n >= 20 else "j"
                        ].tolist()
                    if n == 21:
                        seal["roster"] = z["roster"].tolist()
                (cwd / "evidence/seal.json").write_text(json.dumps(seal))
        lock(cwd, scripts + list(folder.glob("*.np*")), "design.sha256")
        for command in PLAN[n]:
            if command.endswith((" seal", " final")):
                lock(
                    cwd,
                    scripts
                    + list(root.rglob("*.pt"))
                    + list(folder.glob("*.np*"))
                    + list((cwd / "evidence").glob("*.json")),
                    "lock.sha256",
                )
            job(command)
    (root / "SHA256SUMS").write_text(
        "".join(
            f"{sha(p)}  {p.relative_to(root)}\n"
            for p in sorted(root.rglob("*"))
            if p.is_file()
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=int, choices=range(43, 54))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--inputs", type=Path)
    a = p.parse_args()
    run(a.study, a.out.resolve(), a.inputs)
