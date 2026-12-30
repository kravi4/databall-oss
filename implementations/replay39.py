"""Rebuild Study 039 in a fresh local output directory."""

from pathlib import Path
import argparse
import os
import subprocess
import sys

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--train",
        action="store_true",
        help="also fit all nine networks and score validation and test sets with PyTorch",
    )
    args = parser.parse_args()
    src = Path(__file__).resolve().parent / "source/foundation/sprint10"
    work = args.directory.resolve()
    work.mkdir()
    (work / "evidence").mkdir()
    cache = work / "arrays"
    cache.mkdir()
    for job in ["sim", "pilot", "score"] if args.train else ["sim"]:
        subprocess.run(
            [sys.executable, "-B", str(src / (job + ".py"))],
            cwd=work,
            env=dict(os.environ, O=str(cache)),
            check=True,
        )
