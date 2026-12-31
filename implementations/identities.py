# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0", "threadpoolctl==3.6.0", "pyarrow==20.0.0", "duckdb==1.4.3", "scikit-learn==1.8.0"]
# ///
"""Train the optical gap gate and evaluate smoothing and identity repairs."""

import argparse, ast, math, itertools, os, json, subprocess, sys
from pathlib import Path
from scipy.special import softmax
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.linalg import solve_banded
import numpy as np
import pandas as pd
from courts import methods, require, ROOT, sha, source
from optical import fixtures, tracks


def method(version, name):
    k = f"tracking/v{version}/run{version}"
    nodes = [
        x for x in source(k).body if isinstance(x, ast.FunctionDef) and x.name == name
    ]
    require(len(nodes) == 1, name)
    env = globals().copy()
    exec(compile(ast.Module(nodes, type_ignores=[]), k, "exec"), env)
    return env[name]


def run(out, inputs):
    require(
        __debug__ and ROOT.parent not in out.parents and not out.exists(),
        "new external destination",
    )
    out.mkdir(mode=0o700)
    for name in ("optical", "weights", "results"):
        (out / name).mkdir()
    if not inputs:
        fixtures(out)
    path = (inputs or out) / "trajectories.npz"
    tracks(out, path)
    with np.load(path, allow_pickle=False) as data:
        require(data["xy"].shape[1] >= 220, "need at least 220 frames per clip")
        tests = data["xy"][data["split"] == "test"].astype(float)
    # Adapt only sampling support and file count, retaining the original corruption,
    # training, Platt calibration, 5-foot labels and held-out scoring.
    base = ROOT / "source/tracking/v20"
    for file in ("gate20", "links"):
        source("tracking/v20/" + file)
        code = (base / (file + ".py")).read_text()
        if file == "gate20":
            require(
                "12000,replace=False" in code and "len(paths)==8" in code,
                "gate changed",
            )
            code = code.replace(
                "12000,replace=False", "min(12000,len(rows)-130),replace=False"
            ).replace("len(paths)==8", "len(paths)==3")
        (out / (file + ".py")).write_text(code)
    subprocess.run(
        [sys.executable, "-B", "gate20.py"],
        cwd=out,
        check=True,
        env=dict(os.environ, D=str(out), PYTHONPATH=""),
    )
    motion = method(21, "motion")
    swaps = method(25, "swaps")
    assign = method(26, "assign")
    associate = method(27, "associate")
    track = methods("skills_v11/spatial", "track")["track"]
    kalman = methods("skills_v12/measurement", "kalman")["kalman"]
    names = [f"{side}{i}" for side in "HA" for i in range(5)]
    rng = np.random.default_rng(214)
    rows = []
    for g, x in enumerate(tests):
        n = len(x)
        noisy = x + rng.normal(0, 0.6, x.shape)
        seg = np.zeros(n, int)
        obs = np.ones((n, 10), bool)
        z = noisy.reshape(n, 20)
        filtered = {
            "noisy": noisy,
            "019": motion(noisy, seg, obs),
            "021": track(z, True)[1].reshape(x.shape),
            "025": kalman(z, h=0.2, robust=True)[1].reshape(x.shape),
        }
        corrupted = noisy.copy()
        for i in range(10, n - 6, 18):
            length = 1 if i % 4 == 2 else 4
            corrupted[i : i + length, :2] = noisy[i : i + length, [1, 0]]
        t = [dict(zip(names, frame)) for frame in corrupted]
        r = [dict(segment=0) for _ in t]
        ctx = [dict(line=names) for _ in t]
        conf = [dict.fromkeys(names, 0.5) for _ in t]
        filtered["swapped"] = corrupted
        for label, maps in [
            ("035", swaps(t, r, ctx)[0]),
            ("036", assign(t, r, conf, ctx)[0]),
            ("037", associate(t, seg, {}, {}, ctx)[0]),
        ]:
            result = np.empty_like(x)
            for i, mp in enumerate(maps):
                dest = [names.index(mp.get(k, k)) for k in names]
                require(len(set(dest)) == 10, "non-bijective repair")
                result[i, dest] = corrupted[i]
            filtered[label] = result
        np.savez_compressed(out / f"paths-{g}.npz", **filtered)
        for label, y in filtered.items():
            err = np.linalg.norm(y - x, axis=2)
            require(np.isfinite(err).all(), label)
            rows.append(
                [g, label, err.size, np.sqrt((err**2).mean()), (err <= 5).mean()]
            )
    pd.DataFrame(rows, columns=["clip", "method", "n", "rmse_ft", "within5"]).to_csv(
        out / "errors.csv", index=False
    )
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                synthetic=inputs is None,
                input=sha(path),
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
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.out.resolve(), a.inputs)
