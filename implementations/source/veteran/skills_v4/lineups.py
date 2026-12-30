"""Independent diagnostic of player ratings conditional on realized rotations."""

import pandas as pd
import numpy as np
from veteran.statrapm.fit import LINE
from veteran.validation.score import Scores
from .state import ROOT, OUT, HERE, require
from .impact import RAPM, REPS
import json


def main():
    p = pd.read_parquet(OUT / "profiles.parquet")
    legacy = pd.read_parquet(ROOT / "var/veteran/expansion/snapshots.parquet")
    legacy.snapshot = pd.to_datetime(legacy.snapshot, utc=True)
    require(legacy.latest.lt(legacy.snapshot).all(), "incumbent date")
    keys = ["season", "arm", "snapshot", "player_id"]
    legacy["legacy"] = legacy.off + legacy.defense
    models = RAPM + REPS + ["filtered"]
    joined = legacy[keys + ["legacy"]].merge(
        p[keys + models], on=keys, how="left", validate="1:1"
    )
    groups = joined.groupby(["season", "arm", "snapshot"])
    rows = []
    for y in range(2018, 2027):
        c = pd.read_parquet(
            ROOT / "var/court/chains.parquet", filters=[("season", "=", y)]
        )
        ids = c[LINE].to_numpy(int)
        h = c.home.to_numpy(bool)
        home = np.where(h[:, None], ids[:, :5], ids[:, 5:])
        away = np.where(h[:, None], ids[:, 5:], ids[:, :5])
        ix, games = pd.factorize(c.game_id)
        n = np.bincount(ix)
        nh = np.bincount(ix, weights=h)
        score = 100 * (
            np.bincount(ix, weights=h * c.points) / nh
            - np.bincount(ix, weights=(~h) * c.points) / (n - nh)
        )
        first = c.drop_duplicates("game_id").reset_index(drop=True)
        for arm in ["full", "strict"]:
            snaps = sorted(
                joined.loc[
                    (joined.season == y) & (joined.arm == arm), "snapshot"
                ].unique()
            )
            dates = pd.DatetimeIndex(snaps)
            # Game date inferred conservatively from the archive's next-day clock.
            game_day = first.available_at.dt.floor("D") - pd.Timedelta(days=1)
            order = dates.searchsorted(game_day, side="right") - 1
            if arm == "strict":
                order[~first.trusted.to_numpy()] = -1
            for j, stamp in enumerate(snaps):
                subset = order == j
                if not subset.any():
                    continue
                f = groups.get_group((y, arm, stamp)).set_index("player_id")
                use = subset[ix]
                matrix = np.column_stack([home[use], away[use]])
                unique, indices = np.unique(matrix, return_inverse=True)
                ratings = f.reindex(unique)
                a = ratings.legacy.fillna(0)
                out = pd.DataFrame(
                    dict(
                        game_id=games[subset],
                        season=y,
                        snapshot=stamp,
                        actual=score[subset],
                        arm=arm,
                    )
                )
                for name in ["legacy"] + models:
                    points = ratings[name].fillna(a).to_numpy()[indices.reshape(-1, 10)]
                    diff = points[:, :5].sum(1) - points[:, 5:].sum(1)
                    out[name] = (
                        2.5
                        + np.bincount(ix[use], weights=diff, minlength=len(n))[subset]
                        / n[subset]
                    )
                rows.append(out)
    g = pd.concat(rows, ignore_index=True)
    dest = OUT / "lineups"
    dest.mkdir(exist_ok=True)
    a = Scores(dest, json.loads((HERE / "plan.json").read_text()))
    for arm, z in g.groupby("arm"):
        a.panel(
            z,
            "conditional_margin",
            arm,
            "legacy",
            models,
            ["season", "game_id"],
            scope="lineup_diagnostic",
        )
    result = a.finish()
    print(result.groupby("panel").n.first())


if __name__ == "__main__":
    main()
