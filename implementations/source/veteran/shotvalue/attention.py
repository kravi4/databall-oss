"""Use ball-proximate frames to estimate conditional defensive attention."""

import numpy as np
import pandas as pd
from . import CACHE, COURT, OUT


def assignments(distance):
    # One unit per defender spread among the offensive players.
    soft = np.exp(-distance / 3.5)
    return soft / soft.sum(axis=2, keepdims=True)


def summarize(file, g):
    with np.load(file) as d:
        c, ids, xy, b = [d[k] for k in ("clock", "ids", "xy", "ball")]
    time = c[:, 0] * 1000 - c[:, 1]
    start = (1000 * g.q - g.start_sec).to_numpy()
    end = (1000 * g.q - g.end_sec).to_numpy()
    pos = np.searchsorted(start, time, side="right") - 1
    team = ids[:, :, 0]
    pid = ids[:, :, 1]
    off = team == g.team.to_numpy()[pos, None]
    defense = team == g.opponent.to_numpy()[pos, None]
    live = (
        (pos >= 0)
        & (time > start[pos])
        & (time < end[pos])
        & (off.sum(1) == 5)
        & (defense.sum(1) == 5)
    )
    left = (xy[:, :, 0] < 47).sum(1)
    live &= ((left >= 8) & (b[:, 0] < 47)) | ((left <= 2) & (b[:, 0] > 47))
    live &= (
        np.sort(pid, axis=1)
        == np.sort(
            g[[f"{s}{i}" for s in "od" for i in range(1, 6)]].to_numpy(), axis=1
        )[pos]
    ).all(1)
    live &= (
        ((xy >= [-2, -2]) & (xy <= [96, 52])).all((1, 2))
        & (b[:, 2] < 7.5)
        & (b[:, 2] >= 0)
    )
    live &= ((b[:, :2] >= [0, 0]) & (b[:, :2] <= [94, 50])).all(1)
    use = np.flatnonzero(live)
    offs = np.where(off[use])[1].reshape(-1, 5)
    defs = np.where(defense[use])[1].reshape(-1, 5)
    u = use[:, None]
    opp = xy[u, defs]
    attack = xy[u, offs]
    names = pid[u, offs]
    ball = b[u, :2]
    hoop = np.stack(
        [np.where(left[use] >= 8, 5.25, 88.75), np.full(len(use), 25)], axis=1
    )[:, None, :]
    distance = np.linalg.norm(opp[:, :, None, :] - attack[:, None, :, :], axis=3)
    share = assignments(distance)
    radius = np.linalg.norm(attack - hoop, axis=2)
    ball_dist = np.linalg.norm(ball - attack, axis=2)
    ball_rim = np.linalg.norm(ball - hoop, axis=2)
    teammate = np.linalg.norm(attack[:, :, None, :] - attack[:, None, :, :], axis=3)
    tight = (teammate + np.eye(5) * 100).min(2)
    # Require an unambiguous offensive ball handler and exclude him.
    closest = np.sort(ball_dist, axis=1)
    ok = (closest[:, 0] < 3.5) & (closest[:, 1] - closest[:, 0] > 0.65)
    mask = (ball_dist > closest[:, 0, None]) & ok[:, None]
    attention = share.sum(1)
    reach = (share * np.linalg.norm(opp - hoop, axis=2)[:, :, None]).sum(1)
    close = (distance.min(1) < 4).astype(float)
    # Same locations, distance to ball, neighborhood, phase and clock.
    code = np.digitize(radius, [5, 10, 16, 20, 23, 26, 30])
    for z, cuts in [
        (ball_dist, [6, 12, 18, 26, 35]),
        (tight, [6, 12, 20]),
        (ball_rim, [10, 22]),
    ]:
        code = code * (len(cuts) + 1) + np.digitize(z, cuts)
    code = code * 3 + np.where(np.isnan(c[u, 2]), 2, (c[u, 2] < 7).astype(int))
    code = code * 2 + (abs(attack[:, :, 1] - 25) > 18)
    code = code * 2 + ((time[use] - start[pos[use]])[:, None] <= 7)
    keys = names[mask].astype(np.int64) * 100000 + code[mask]
    items, idx = np.unique(keys, return_inverse=True)
    z = pd.DataFrame(
        dict(
            player_id=items // 100000,
            cell=items % 100000,
            n=np.bincount(idx),
            attention=np.bincount(idx, attention[mask]),
            pull=np.bincount(idx, reach[mask]),
            tight=np.bincount(idx, close[mask]),
        )
    )
    z["game_id"] = g.game_id.iloc[0]
    z["available_at"] = g.available_at.iloc[0]
    z["trusted"] = g.trusted.iloc[0]
    return z


def run():
    raw = pd.read_parquet(COURT / "chains.parquet", filters=[("season", "=", 2016)])
    games = raw.groupby("game_id")
    frames = sorted((COURT / "frames").glob("*.npz"))
    assert len(frames) == 631
    batch = []
    for i, file in enumerate(frames, 1):
        v = summarize(file, games.get_group(file.stem))
        batch.append(v)
        if i % 60 == 0 or i == len(frames):
            chunk = pd.concat(batch, ignore_index=True)
            chunk.to_parquet(CACHE / f"cells_{i:04d}.parquet", index=False)
            print(i, chunk.n.sum(), flush=True)
            batch = []
    fit()


COLS = ["attention", "pull", "tight"]
SPLIT = pd.Timestamp("2015-12-10", tz="UTC")
END = pd.Timestamp("2016-02-01", tz="UTC")


def residuals(d, reference):
    means = reference[COLS].sum() / reference.n.sum()
    expected = (reference[COLS] + means * 50).div(reference.n + 50, axis=0)
    pred = expected.reindex(d.cell).fillna(means)
    delta = d[COLS].to_numpy() - pred.to_numpy() * d.n.to_numpy()[:, None]
    output = pd.DataFrame(delta, columns=COLS)
    output["player_id"] = d.player_id.to_numpy()
    output["n"] = d.n.to_numpy()
    y = output.groupby("player_id").sum()
    y[COLS] = y[COLS].div(y.n + 2500, axis=0)
    return y


def fit():
    import duckdb

    with duckdb.connect() as d:
        d.execute("set threads=2;set timezone='UTC'")
        counts = d.sql(f"""select player_id,cell,trusted, available_at<timestamptz '{SPLIT}' early,
        sum(n)::bigint n,sum(attention) attention,sum(pull) pull,sum(tight) tight,
        max(available_at) latest from '{CACHE}/cells_*.parquet' group by all""").df()
    assert counts.latest.max() < END
    rows = []
    checks = []
    for arm in ["full", "strict"]:
        z = counts[(arm == "full") | counts.trusted]
        early = z[z.early]

        def pool(a):
            return a.groupby("cell")[COLS + ["n"]].sum()

        first = residuals(early, pool(early))
        late = residuals(z[~z.early], pool(early))
        ids = late[late.n >= 3000].index.intersection(first[first.n >= 3000].index)
        for tag in COLS:
            a = first.loc[ids, tag]
            b = late.loc[ids, tag]
            checks.append(
                [
                    arm,
                    tag,
                    len(a),
                    a.corr(b),
                    np.sqrt(np.mean(b**2)),
                    np.sqrt(np.mean((b - a) ** 2)),
                ]
            )
        all_rows = residuals(z, pool(z))
        all_rows["arm"] = arm
        all_rows["latest"] = z.latest.max()
        rows.append(all_rows.reset_index())
    pd.concat(rows).to_csv(OUT / "attention.csv", index=False)
    pd.DataFrame(
        checks,
        columns="arm metric players split_correlation neutral_rmse earlier_rmse".split(),
    ).to_csv(OUT / "attention_test.csv", index=False)


if __name__ == "__main__":
    run()
