"""Freeze the validated study comparators and appearance index for small workers."""

import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd

FOLDER = Path(__file__).resolve().parent / "baseline"
FILES = ("player", "team", "references", "rotation", "box")


def checksum(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root=FOLDER):
    expected = json.loads((root / "manifest.json").read_text())
    for key in FILES:
        if checksum(root / (key + ".parquet")) != expected[key]:
            raise ValueError("Invalid benchmark input " + key)
    return root


def frozen():
    root = verify()
    return tuple(pd.read_parquet(root / (k + ".parquet")) for k in FILES[:-1])


def refit():
    from .reference import comparisons, player_refit, team_refit, with_recent, PRIOR

    refs = pd.DataFrame(
        comparisons(), columns=["panel", "metric", "model", "cases", "rmse"]
    )
    people, teams, refs = with_recent(player_refit(), team_refit(), refs)
    rotation = pd.read_csv(
        PRIOR / "statrapm/results/rotation.csv", parse_dates=["move_date", "snapshot"]
    ).drop(columns="latest")
    return people, teams, refs, rotation


def build():
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        frames = refit()
    if not frames[2].model.str.startswith("sdhq.").any():
        raise ValueError("SportsDataHQ references required to replace baseline")
    FOLDER.mkdir(exist_ok=True)
    for name, frame in zip(FILES[:-1], frames, strict=True):
        print(name, len(frame), list(frame.columns))
        frame.to_parquet(FOLDER / (name + ".parquet"), compression="zstd", index=False)
    shutil.copyfile("var/court/box.parquet", FOLDER / "box.parquet")
    results = {k: checksum(FOLDER / (k + ".parquet")) for k in FILES}
    (FOLDER / "manifest.json").write_text(json.dumps(results, indent=2) + "\n")
    for actual, expected in zip(frozen(), frames, strict=True):
        pd.testing.assert_frame_equal(
            actual, expected.reset_index(drop=True), check_exact=True
        )


if __name__ == "__main__":
    build()
