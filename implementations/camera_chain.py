# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "opencv-python-headless==4.14.0.94"]
# ///
"""Generate, train, render and evaluate the Study 054 camera experiment."""

import argparse, json, os, runpy, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from native import check, ROOT, sha
from cascade import lock
import worlds


def controls(folder):
    # Reconstruct 053's four non-neural comparators from coordinates alone.
    sys.path.insert(0, str(folder))
    from recover24 import bridge
    from metrics24 import ticks, rows, uniform

    with np.load(folder / "L.npz") as z:
        ids = z["ids"][:, :2]
        a = np.take_along_axis(z["x"], ids[:, None, :, None], axis=2).astype(float)
        initial = np.take_along_axis(z["initial"], ids[:, :, None], axis=1).astype(
            float
        )
        seen = np.take_along_axis(z["visible"], ids[:, None], axis=2).all(2) & (
            ticks % 5 == 0
        )
    n = len(a)
    times = uniform(n, 8)
    fix = a[np.arange(n)[:, None], times - 1]
    arms = {
        "u8": fix,
        "noise8": fix + np.random.default_rng(35).normal(size=fix.shape),
        "swap8": np.where(
            np.random.default_rng(49).random((n, 8, 1, 1)) < 0.1, fix[:, :, ::-1], fix
        ),
    }
    hidden = np.broadcast_to(ticks % 10 != 0, (n, 80))
    record = {
        k: rows(bridge(initial, times, v), a, hidden)[None] for k, v in arms.items()
    }
    observed = np.where(seen, ticks, 0)
    lo = np.maximum.accumulate(observed, axis=1)
    hi = np.minimum.accumulate(np.where(seen, ticks, 81)[:, ::-1], axis=1)[:, ::-1]
    hi = np.where(hi == 81, lo, hi)
    f = np.concatenate([initial[:, None], a], axis=1)
    w = ((ticks - lo) / (hi - lo).clip(1))[..., None, None]
    r = np.arange(n)[:, None]
    cam = f[r, lo] * (1 - w) + f[r, hi] * w
    record["camera"] = rows(cam, a, ~seen)[None]
    np.savez(folder / "rows.npz", **record)


def run(root, inputs):
    check(
        __debug__
        and not root.exists()
        and ROOT.parent not in root.parents
        and shutil.which("shasum"),
        "need shasum and a new external directory",
    )
    root.mkdir(mode=0o700)
    old = root / "foundation/sprint24"
    cur = root / "foundation/sprint25"
    for d in [old, cur]:
        (d / "evidence").mkdir(parents=True)
    scripts = []
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, k = row.split("  ", 1)
        if k.startswith(
            (
                "source/foundation/sprint24/",
                "source/foundation/sprint25/",
                "source/tracking/v27/geometry21.py",
            )
        ) and k.endswith(".py"):
            check(sha(ROOT / k) == h, k)
            p = root / Path(k).relative_to("source")
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / k, p)
            scripts.append(p)
    env = dict(os.environ, Z=str(old), V25=str(cur), PYTHONPATH="")

    def job(cwd, *args):
        print(*args, flush=True)
        with (cwd / "run.log").open("a") as f:
            subprocess.run(
                [sys.executable, "-Bu", *args],
                cwd=cwd,
                check=True,
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
            )

    if inputs:
        for key, dest in [("053", old / "L.npz"), ("054", cur / "M.npz")]:
            source = inputs / key / "panel.npz"
            check(source.is_file() and not source.is_symlink(), key)
            shutil.copyfile(source, dest)
    else:
        job(old, "sim24.py")
    specs = json.loads(worlds.SCHEMA.read_text())
    with np.load(old / "L.npz") as a:
        worlds.validate(dict(a), specs["053"])
        seen = {x.tobytes() for x in a["x"]}
    controls(old)
    lock(cur, scripts + [old / "L.npz", old / "rows.npz"], "design.sha256")
    job(cur, "vision25.py")
    job(cur, "model25.py")
    if inputs:
        os.environ["V25"] = str(cur)
        frames = runpy.run_path(str(cur / "sim25.py"))["frames"]
        with np.load(cur / "M.npz") as z:
            panel = dict(z)
        worlds.validate(panel, specs["054"])
        check(
            not any(x.tobytes() in seen for x in panel["x"]), "development/test overlap"
        )
        hashes = {}
        for i in range(1200):
            p = cur / f"m{i}.bin"
            with p.open("xb") as f:
                for jpg in frames(panel, i):
                    f.write(len(jpg).to_bytes(4, "little") + jpg)
            hashes[p.name] = sha(p)
        (cur / "evidence/seal.json").write_text(
            json.dumps(dict(sha=sha(cur / "M.npz"), frames=hashes))
        )
    else:
        job(cur, "sim25.py")
    lock(
        cur,
        scripts
        + [cur / "ridge.npy", cur / "evidence/policy.json", cur / "evidence/seal.json"],
        "lock.sha256",
    )
    job(cur, "bench25.py", "final")
    check((cur / "evidence/results.json").is_file(), "no scores")
    (root / "manifest.json").write_text(
        json.dumps(
            dict(
                runner=sha(Path(__file__)),
                synthetic=not inputs,
                development=sha(old / "L.npz"),
                evaluation=sha(cur / "M.npz"),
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
    args = p.parse_args()
    run(args.out.resolve(), args.inputs)
