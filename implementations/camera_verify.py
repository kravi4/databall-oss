# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5"]
# ///
"""Recompute camera totals, report paper residuals and compare two executions."""

from pathlib import Path
import argparse, json, re
import numpy as np
from native import ROOT, check


def verify(root):
    d = root / "foundation/sprint25"
    summary = json.loads((d / "evidence/results.json").read_text())
    arms = summary["arms"]
    with np.load(d / "M.npz") as z:
        rot = z["call"] == 3
        target = np.take_along_axis(z["x"], z["ids"][:, None, :2, None], axis=2)
    check(rot.any(), "no rotation plays")
    report = {}
    paper = (ROOT.parent / "research/studies/054/main.tex").read_text()
    with np.load(d / "pred.npz") as predictions, np.load(d / "rows.npz") as rows:
        check(set(rows) == set(predictions) == set(arms), "missing arm")
        for key in rows:
            a = rows[key]
            check(
                a.shape == (1200, 5)
                and (a[:, 0] == 128).all()
                and np.isfinite(a).all(),
                key,
            )
            err = np.linalg.norm(predictions[key].astype(float) - target, axis=-1)[
                :, np.arange(1, 81) % 5 != 0, :
            ]
            # Float32 prediction export can move a boundary observation across five feet.
            worst = err.max(axis=(1, 2))
            check(
                ((worst <= 5.00002) | (a[:, 2] == 0)).all()
                and ((worst >= 4.99998) | (a[:, 2] == 1)).all(),
                key,
            )
            den, hits, whole, sq, identity = a.sum(0)
            observed = np.array(
                [
                    whole / 1200,
                    hits / den,
                    np.sqrt(sq / den),
                    a[rot, 2].mean(),
                    identity / den,
                ]
            )
            check(np.allclose(observed, arms[key]["metrics"], rtol=0, atol=1e-10), key)
            match = re.search("^" + re.escape(key) + r" & ([0-9.]+) & ", paper, re.M)
            if match:
                expected = round(float(match.group(1)) * 12)
                report[key] = dict(
                    measured=int(whole),
                    paper=expected,
                    difference=int(whole) - expected,
                )
    check("full" in report, "reference table missing")
    return report


def compare(a, b):
    for f in ["M.npz", "ridge.npy", "pixels.npy", "pred.npz", "rows.npz"]:
        paths = [x / "foundation/sprint25" / f for x in (a, b)]
        if f.endswith(".npy"):
            check(np.array_equal(*map(np.load, paths), equal_nan=True), f)
        else:
            with np.load(paths[0]) as x, np.load(paths[1]) as y:
                check(
                    set(x) == set(y)
                    and all(np.array_equal(x[k], y[k], equal_nan=True) for k in x),
                    f,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument("--require-paper", action="store_true")
    args = p.parse_args()
    report = verify(args.run)
    print(json.dumps(report, indent=2))
    if args.compare:
        compare(args.run, args.compare)
        check(verify(args.compare) == report, "score mismatch")
    if args.require_paper:
        check(all(v["difference"] == 0 for v in report.values()), "paper residual")
