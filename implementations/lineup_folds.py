# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pyarrow==20.0.0", "numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0", "torch==2.8.0", "scikit-learn==1.8.0"]
# [tool.uv.sources]
# torch = [{ index = "torch-cpu", marker = "sys_platform == 'linux'" }]
# [[tool.uv.index]]
# name = "torch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Study 001 training and prediction on point-in-time lineups."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from native import ROOT, check, sha
from kernels.lineup import SKILLS

YEARS = range(2015, 2027)
ARMS = ["full", "strict"]


def demo(out):
    rng = np.random.default_rng(501)
    rows = []
    for y in YEARS:
        for g in range(28):
            for slot in range(10):
                rows.append(
                    [
                        y,
                        g,
                        slot,
                        f"{y}-02-01",
                        g % 3 != 0,
                        100 + g % 15,
                        g % 2,
                        10 + g % 7,
                        *rng.normal(size=len(SKILLS) + 2),
                    ]
                )
    pd.DataFrame(
        rows,
        columns=[
            "season",
            "case",
            "slot",
            "available_at",
            "trusted",
            "actual",
            "home",
            "size",
            "off",
            "stop",
            *SKILLS,
        ],
    ).to_csv(out, index=False)


def run(out, inputs):
    check(
        __debug__ and not out.exists() and ROOT.parent not in out.parents,
        "new external destination",
    )
    out.mkdir(mode=0o700)
    f = inputs or out / "lineups.csv"
    if not inputs:
        demo(f)
    a = pd.read_csv(f).sort_values(["season", "case", "slot"]).reset_index(drop=True)
    a.available_at = pd.to_datetime(a.available_at, utc=True)
    fields = ["available_at", "actual", "home", "size", "trusted"]
    groups = a.groupby(["season", "case"])
    check(
        set(a.season) == set(YEARS)
        and groups.size().eq(10).all()
        and groups.slot.nunique().eq(10).all()
        and a.slot.isin(range(10)).all()
        and groups[fields].nunique().eq(1).all().all(),
        "incomplete lineup",
    )
    check(
        a.trusted.isin([0, 1]).all()
        and a.home.isin([0, 1]).all()
        and a["size"].gt(0).all()
        and np.isfinite(a[["off", "stop", "actual", "size", *SKILLS]]).all().all(),
        "invalid skill panel",
    )
    code = ROOT / "source/veteran/skills_v5/model.py"
    check(
        f"{sha(code)}  source/veteran/skills_v5/model.py"
        in (ROOT / "SHA256SUMS").read_text().splitlines(),
        "archive mismatch",
    )
    env = dict(
        OUT=out, ARMS=ARMS, YEARS=YEARS, SKILLS=SKILLS, require=check, __name__="model"
    )
    exec(
        compile(
            code.read_text().replace(
                "from .data import OUT, SKILLS, ARMS, YEARS, require", ""
            ),
            str(code),
            "exec",
        ),
        env,
    )
    p = a[["off", "stop", *SKILLS]]
    p.to_parquet(out / "profiles.parquet")
    m = a.iloc[::10][["season", "case", *fields]].copy()
    m[env["INDEX"]] = np.arange(1, len(a) + 1).reshape(-1, 10)
    m["known"] = 10
    for y in YEARS:
        for arm in ARMS:
            g = m[m.season == y]
            if arm == "strict":
                g = g[g.trusted.astype(bool)]
            check(
                len(g) > 0
                and (g.available_at > pd.Timestamp(f"{y - 1}-06-01", tz="UTC")).all(),
                "ineligible season",
            )
            g.to_parquet(out / f"match_{y}_{arm}.parquet")
    env["main"]()
    rows = []
    for y in list(YEARS)[1:]:
        for arm in ARMS:
            model, x, d = env["load"](p, y, arm)
            g = pd.read_parquet(out / f"match_{y}_{arm}.parquet")
            ids = g[env["INDEX"]].values
            pred = env["units"](model, x, ids.reshape(-1, 5))
            _, base = env["baseline"](g, env["table"](p, ["off", "stop"]))
            for k, label in enumerate(env["ALL"]):
                yhat = d["average"] + base + pred[::2, k, 0] - pred[1::2, k, 1]
                rows.append(
                    g[["case", "season", "actual"]].assign(
                        arm=arm, method=label, pred=yhat
                    )
                )
    pd.concat(rows).to_csv(out / "scores.csv", index=False)
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                synthetic=inputs is None,
                inputs=sha(f),
                runner=sha(Path(__file__)),
                archive=sha(code),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.out.resolve(), a.inputs)
