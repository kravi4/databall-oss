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
"""Independently measure hidden trajectories from the saved 042 forecasts."""

from pathlib import Path
import argparse, json
import numpy as np
import torch
from native import check


def verify(folder):
    result = []
    for panel, n in ((3, 1200), (4, 600)):
        with np.load(folder / f"p{panel}.npz", allow_pickle=False) as a:
            j = (
                torch.randperm(
                    n, generator=torch.Generator().manual_seed(5910 + panel)
                ).numpy()
                % 10
            )
            truth = a["x"][np.arange(n), :, j]
        check(truth.shape == (n, 40, 2), "invalid target")
        with np.load(folder / f"metrics{panel}.npz", allow_pickle=False) as rows:
            for method in ("temporal", "ABCDEF"):
                mse = []
                for index, seed in enumerate((17, 27, 41)):
                    with np.load(
                        folder / f"pred{panel}-{seed}.npz", allow_pickle=False
                    ) as z:
                        pred = z[method]
                    check(pred.shape == truth.shape, "wrong prediction shape")
                    losses = np.square(pred - truth).sum(-1).mean(1)
                    np.testing.assert_allclose(
                        losses, rows[method][index, :, 0], rtol=2e-6, atol=1e-6
                    )
                    mse.append(losses)
                score = float(np.sqrt(np.mean(mse, dtype=float)))
                reference = {
                    3: {"temporal": 3.546, "ABCDEF": 4.277},
                    4: {"temporal": 8.745, "ABCDEF": 6.386},
                }[panel][method]
                result.append(
                    dict(
                        panel=panel,
                        method=method,
                        n=n,
                        rmse=score,
                        reference=reference,
                        match=round(score, 3) == reference,
                    )
                )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    r = verify(p.parse_args().folder)
    print(json.dumps(r, indent=2))
    if not all(a["match"] for a in r):
        raise SystemExit(1)
