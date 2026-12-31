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
"""Re-score the relational checkpoints on both frozen synthetic populations."""

import argparse
import json
import os
from pathlib import Path
import sys


def replay(models, fresh):
    os.environ["W"] = str(models.resolve())
    sys.path.insert(
        0, str(Path(__file__).resolve().parent / "source/foundation/sprint12")
    )
    import common as c
    import numpy as np
    import torch as t

    c.eval11.W = models.resolve()
    with np.load(fresh, allow_pickle=False) as data:
        follow = (t.tensor(data["x"]), t.tensor(data["j"]))
    checks = []
    with t.no_grad():
        for (x, j), expected, size in [
            (c.read(2), 11.714, 1000),
            (follow, 17.730, 1200),
        ]:
            if x.shape != (size, 40, 11, 2) or j.shape != (size,):
                raise ValueError("population shape")
            y, m = c.view(x, j, "0")
            b = c.anchor(y, m)
            errors = []
            for s in c.seeds:
                p = c.oldpred(c.earlier("eleven", s), y, m, b)
                errors.append(float((p[m] - x[m]).square().sum(-1).double().mean()))
            value = float(np.sqrt(np.mean(errors)))
            checks.append(
                dict(
                    plays=size,
                    seed_mse=errors,
                    rmse=value,
                    expected=expected,
                    match=round(value, 3) == expected,
                )
            )
    return dict(torch=str(t.__version__), numpy=np.__version__, checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("fresh", type=Path)
    args = parser.parse_args()
    result = replay(args.models, args.fresh)
    print(json.dumps(result, indent=2))
    if not all(x["match"] for x in result["checks"]):
        sys.exit(1)
