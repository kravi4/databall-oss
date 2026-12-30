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
"""Fit local study components, score untouched predictions and record provenance."""

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import csv
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from reproduce import ROOT, SCHEMAS, plans, digest, encode, evaluate, headline
from replay_stats import require, check
from train_tables import fit_table, table_example, split
from train_team import cells, fit_cells, shot_example, zone_fit
from train_motion import motion_fit, plays


# Mapping is deliberately explicit. Never label a different study's model as native.
def method(i):
    if i in (61, 65, 69):
        return "accounting", {
            61: "Matched on/off counts",
            65: "Discovery and later game sign tests",
            69: "Signed team displacement",
        }[i]
    if i in (1, 23, 68):
        return "original fit", {
            1: "V5 five-head lineup",
            23: "Conditional logit, 29 choices",
            68: "Five hierarchical negative-binomial fits",
        }[i]
    if i == 64:
        return "original component", "Zone offsets plus matched dunk counts"
    if i in (3, 6):
        return "component", "V8 participation and workload hurdle"
    if i in (7, 11):
        return "component", "V8 Gaussian location and scale"
    if i in (16, 17, 21, 22, 25, 26):
        return "adaptation", "Logistic or multinomial forecast"
    if i == 31:
        return "adaptation", "Dual ridge half-sample reliability"
    if i == 63:
        return "adaptation", "Pooled recipient conversion prior"
    if i in (9, 14, 19):
        return "component", "V19 motion bridge"
    if i in (20, 29, 35):
        return "component", "Graph gap mixture" if i == 20 else "Robust gap mixture"
    if i == 34:
        return "adaptation", "Proposal calibration using logistic regression"
    if i in (36, 37):
        return "component", "V26 masked graph"
    if i < 39:
        return "component", "Chronological residual projection"
    return "component", {
        39: "JEPA, single seed and mask",
        40: "Relational trajectory mixture",
        41: "Temporal opponent convolution",
        42: "Temporal ridge",
        43: "Dilated expert",
        44: "Cold-start temporal transfer",
        45: "Cold-start intent network",
        46: "Hierarchical waypoint head",
        47: "Recurrent reaction",
        48: "Equivariant graph",
        49: "Defensive memory",
        50: "Identity rank network",
        51: "Continuity blend",
        52: "Conditional generator and vector field",
        53: "Continuity blend",
        54: "Motion bridge",
        55: "Temporal attention",
        56: "Temporal attention with initial gap",
        57: "Continuity blend",
        58: "Geometric regression head",
        59: "Temporal attention",
        60: "Geometric regression head",
        62: "Learned path selection",
        66: "Learned path selection",
        67: "Geometric regression head",
        70: "Ten-slot continuity blend",
    }[i]


def templates(plan):
    i = int(plan["id"])
    k = plan["design"]
    if i == 34:
        r = np.random.default_rng(34)
        g = pd.DataFrame(
            dict(
                image=np.arange(480) // 12,
                proposal=np.arange(480) % 12,
                confidence=r.uniform(size=480),
                contrast=r.normal(size=480),
            )
        )
        g["split"] = np.where(g.image < 30, "train", "test")
        g["matched"] = (g.confidence + 0.15 * g.contrast > 0.45).astype(int)
        g["truth"] = g.groupby("image").matched.transform("sum") + 2
    elif plan["area"] in ["Tracking", "Simulation"]:
        g = plays()
    elif plan["area"] == "Teammates":
        g = cells(i)
    else:
        g = table_example(i, k)
    tables = {f"{i:03}.csv": g}
    if i == 64:
        tables["064-shots.csv"] = shot_example()
    return tables


def detection(g, path):
    check(g, "image proposal", "confidence contrast truth", "matched")
    require(
        g.groupby("image").split.nunique().eq(1).all()
        and g.groupby("image").truth.nunique().eq(1).all(),
        "split image",
    )
    require(
        g.confidence.between(0, 1).all()
        and (
            g.groupby("image").matched.sum() <= g.groupby("image").truth.first()
        ).all(),
        "invalid proposals",
    )
    train, test = split(g)
    fields = ["confidence", "contrast"]
    model = LogisticRegression().fit(train[fields], train.matched)
    np.savez(path / "detection.npz", weights=model.coef_, bias=model.intercept_)
    for key, keep in [
        ("ref", test.confidence >= 0.5),
        ("alt", model.predict(test[fields]) == 1),
    ]:
        test[key + "_hits"] = test.matched * keep
        test[key + "_boxes"] = np.asarray(keep, int)
    return (
        test.groupby("image")
        .agg(
            dict(
                truth="first",
                ref_hits="sum",
                alt_hits="sum",
                ref_boxes="sum",
                alt_boxes="sum",
            )
        )
        .reset_index()
    )


def read(raw, example):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    header = next(reader, [])
    require(
        len(set(header)) == len(header) and set(header) == set(example),
        "incorrect columns, see synthetic template",
    )
    require(all(len(row) == len(header) for row in reader), "ragged CSV")
    g = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    require(
        not g.empty and all(s.str.strip().ne("").all() for _, s in g.items()),
        "blank field",
    )
    return g[list(example)]


def study(plan, inputs, path):
    sid = plan["id"]
    i = int(sid)
    k = plan["design"]
    torch.manual_seed(2026 + i)
    g = inputs[sid + ".csv"]
    split(g)
    extra = {}
    if i == 34:
        z = detection(g, path)
    elif plan["area"] in ["Tracking", "Simulation"]:
        z = motion_fit(g, i, k, path)
    elif plan["area"] == "Teammates":
        z = fit_cells(g, i, path)
        if i == 64:
            extra = zone_fit(inputs["064-shots.csv"], path)
    else:
        z = fit_table(g, i, k, path)
    data = z[SCHEMAS[k].split()].to_csv(index=False, lineterminator="\n").encode()
    scored = evaluate(plan, data)
    return data, dict(
        study=sid,
        algorithm=method(i)[1],
        scope=method(i)[0],
        split_rows=g.split.value_counts().to_dict(),
        diagnostics=extra,
        **scored,
    )


def train(ids, dest, source=None):
    require(__debug__, "run without -O so numerical assertions stay active")
    require(not dest.exists() and not dest.is_symlink(), "use a fresh output directory")
    require(
        ROOT.parent not in dest.resolve().parents,
        "outputs must stay outside the checkout",
    )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    registry = plans()
    if source:
        for sid in ids:
            for name in [sid + ".csv"] + (["064-shots.csv"] if sid == "064" else []):
                p = source / name
                require(p.is_file() and not p.is_symlink(), f"missing or linked {name}")
    code = (
        list(ROOT.glob("*.py"))
        + list(ROOT.glob("kernels/*.py"))
        + list(ROOT.glob("portable/*.py"))
        + list(ROOT.glob("source/veteran/skills_v*/plan.json"))
        + [ROOT / "studies.json", ROOT / "endpoints.psv"]
    )
    meta = dict(
        mode="own" if source else "synthetic",
        ids=ids,
        seed="2026 + paper ID unless fixed by study",
        python=sys.version.split()[0],
        numpy=np.__version__,
        pandas=pd.__version__,
        torch=str(torch.__version__),
        sklearn=sklearn.__version__,
        scipy=scipy.__version__,
        code={str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in code},
        inputs={},
    )
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        out = Path(scratch) / "reports"
        out.mkdir(mode=0o700)
        (out / "predictions").mkdir()
        if not source:
            (out / "inputs").mkdir()
        lines = [
            "# Training and evaluation",
            "",
            f"Mode **{meta['mode']}**. See training.md in the checkout for study-specific scope. These are new runs, not historical estimates.",
            "",
            "| Study | Scope | Method | Metric | Value |",
            "|---|---|---|---|---|",
        ]
        for sid in ids:
            plan = registry[sid]
            path = out / sid
            path.mkdir()
            try:
                inputs = {}
                for name, frame in templates(plan).items():
                    if source:
                        raw = (source / name).read_bytes()
                    else:
                        raw = frame.to_csv(index=False, lineterminator="\n").encode()
                        (out / "inputs" / name).write_bytes(raw)
                    inputs[name] = read(raw, frame)
                    meta["inputs"][name] = digest(raw)
                data, result = study(plan, inputs, path)
                (out / "predictions" / (sid + ".csv")).write_bytes(data)
                result["mode"] = meta["mode"]
                result["endpoint"] = plan["quantity"]
                (path / "report.json").write_text(encode(result))
                metric, value = headline(plan, result["results"])
                lines.append(
                    f"| [{sid}]({sid}/report.json) | {result['scope']} | {result['algorithm']} | {metric} | {value:.6g} |"
                )
                print(sid, result["algorithm"], metric, round(value, 6), flush=True)
            except Exception as e:
                raise ValueError(f"{sid} failed: {e}") from e
        (out / "manifest.json").write_text(encode(meta))
        (out / "README.md").write_text("\n".join(lines) + "\n")
        (out / "SHA256SUMS").write_text(
            "".join(
                f"{digest(p.read_bytes())}  {p.relative_to(out)}\n"
                for p in sorted(out.rglob("*"))
                if p.is_file()
            )
        )
        require(not dest.exists() and not dest.is_symlink(), "destination changed")
        out.rename(dest)


if __name__ == "__main__":
    if sys.argv[1:] == ["--guide"]:
        print("# Training matrix for all 70 papers\n")
        print(
            "[Training guide](training.md) · [Original source index](INDEX.md) · [Scoring contracts](recipes.md)\n"
        )
        print(
            "Run `uv run --script implementations/train.py 002 --out ../fit-002` from the project root. Substitute any ID below. Supply the listed columns in `NNN.csv` for your own run. The paper link describes the original experiment. The method column describes the compact run.\n"
        )
        print("| Paper | Endpoint | Scope | Method | Required headers |")
        print("|---|---|---|---|---|")
        for sid, plan in plans().items():
            scope, name = method(int(sid))
            headers = "<br>".join(
                f"{fn} → `{','.join(frame)}`" for fn, frame in templates(plan).items()
            )
            print(
                f"| [{sid}](../research/studies/{sid}/main.pdf) | {plan['quantity']} | {scope} | {name} | {headers} |"
            )
        sys.exit()
    if sys.argv[1:] == ["--test"]:
        import unittest

        unittest.main(module="test_training", argv=["train"], verbosity=2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", help="all or paper ID")
    parser.add_argument("--inputs", type=Path, help="directory of local training CSVs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ids = list(plans()) if args.study == "all" else [args.study.zfill(3)]
    if not set(ids) <= plans().keys():
        parser.error("unknown study")
    try:
        train(ids, args.out, args.inputs)
    except (ValueError, OSError) as e:
        parser.error(str(e))
