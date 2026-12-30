"""Join real half-second player locations to possession intervals and shots."""

import numpy as np
import pandas as pd
from . import OUT, CACHE
from .pairs import LINE

METRICS = [
    "spacing",
    "defender_gap",
    "off_ball_gap",
    "perimeter",
    "rim",
    "off_ball_speed",
    "ball_pressure",
    "paint_help",
]
EXPOSURE = ["off", "off", "off_ball", "off", "off", "moving", "handling", "def"]
ZONES = ["off", "off_ball", "moving", "handling", "def"]


def geometry(file, ledger, shots):
    with np.load(file) as d:
        clock, ids, xy, ball = [d[k] for k in ["clock", "ids", "xy", "ball"]]
    # Increasing elapsed game time within disjoint 1000-second period bands.
    time = clock[:, 0] * 1000 - clock[:, 1]
    start = (ledger.q * 1000 - ledger.start_sec).to_numpy()
    end = (ledger.q * 1000 - ledger.end_sec).to_numpy()
    assert (np.diff(start) >= 0).all()
    ix = np.searchsorted(start, time, side="right") - 1
    team = ids[:, :, 0]
    players = ids[:, :, 1]
    holding = ledger.team.to_numpy()[ix]
    attack = team == holding[:, None]
    oncourt = np.sort(ledger[LINE].to_numpy(), axis=1)
    # Require all ten players and both team identities, excluding ambiguous boundaries.
    live = (
        (ix >= 0) & (time < end[ix]) & (time > start[ix]) & ((attack.sum(axis=1)) == 5)
    )
    live &= (team == ledger.opponent.to_numpy()[ix, None]).sum(axis=1) == 5
    live &= (np.sort(players, axis=1) == oncourt[ix]).all(axis=1)
    live &= ((xy >= [-2, -2]) & (xy <= [96, 52])).all(axis=(1, 2))
    front = xy[:, :, 0] < 47
    left = front.sum(axis=1) >= 8
    right = (~front).sum(axis=1) >= 8
    settled = live & ((left & (ball[:, 0] < 47)) | (right & (ball[:, 0] > 47)))
    settled &= (
        (ball[:, 0] >= 0) & (ball[:, 0] <= 94) & (ball[:, 1] >= 0) & (ball[:, 1] <= 50)
    )
    hoop = np.column_stack([np.where(left, 5.25, 88.75), np.full(len(left), 25)])
    radius = np.linalg.norm(xy - hoop[:, None, :], axis=2)
    dist = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=3)
    same = team[:, :, None] == team[:, None, :]
    nearest = np.where(same, np.inf, dist).min(axis=2)
    spacing = (same * dist).sum(axis=2) / 4
    bdist = np.linalg.norm(xy - ball[:, None, :2], axis=2)
    near = np.where(attack, bdist, np.inf)
    handler = (
        (near == near.min(axis=1)[:, None]) & (near <= 3.5) & (ball[:, 2, None] < 7.5)
    )
    secure = handler.sum(axis=1) == 1
    off = settled[:, None] & attack
    away = off & ~handler & secure[:, None]
    defending = settled[:, None] & ~attack
    delta = np.diff(time, prepend=-1)
    speed = np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=2) / np.maximum(
        0.01, delta[:, None]
    )
    span = np.diff(clock[:, 3], prepend=0) / 1000
    moving = (
        away
        & np.roll(away, 1, axis=0)
        & (players == np.roll(players, 1, axis=0))
        & (ix == np.roll(ix, 1))[:, None]
    )
    moving &= ((delta > 0.32) & (delta < 0.7) & (abs(delta - span) < 0.16))[:, None] & (
        speed < 30
    )
    masks = [off, away, moving, handler & off, defending]
    values = [
        spacing,
        nearest,
        nearest,
        radius >= 22,
        radius < 8,
        speed,
        nearest < 4,
        radius < 8,
    ]
    people, who = np.unique(players.ravel(), return_inverse=True)

    def total(z):
        return np.bincount(who, z.ravel().astype(float), minlength=len(people))

    rows = pd.DataFrame(
        dict(player_id=people, **{tag: total(m) for tag, m in zip(ZONES, masks)})
    )
    for field, val, parent in zip(METRICS, values, EXPOSURE):
        rows[field] = total(np.where(masks[ZONES.index(parent)], val, 0))
    # Game clock marks are rounded. Choose a ball-proximate shooter observation
    # inside a fixed pre-event window without using makes or misses for selection.
    goal = (shots.q * 1000 - shots.remaining).to_numpy()
    sample = np.searchsorted(time, goal, side="left")[:, None] - np.arange(1, 6)
    lag = goal[:, None] - time[sample]
    shooters = players[sample] == shots.shooter.to_numpy()[:, None, None]
    p = shooters.argmax(2)
    gap = bdist[sample, p]
    valid = (
        (sample >= 0)
        & live[sample]
        & shooters.any(axis=2)
        & (lag >= 0.2)
        & (lag <= 1.9)
    )
    valid &= (
        (holding[sample] == shots.team_id.to_numpy()[:, None])
        & (gap < 4)
        & (ball[sample, 2] <= 10)
    )
    cost = np.where(valid, gap + 0.5 * abs(lag - 0.85), np.inf)
    matched = valid.any(1)
    ii = np.flatnonzero(matched)
    jj = cost[matched].argmin(1)
    a = sample[ii, jj]
    b = p[ii, jj]
    selected = shots.iloc[ii].copy()
    selected["lag"] = lag[ii, jj]
    selected["ball_distance"] = gap[ii, jj]
    selected["opponent_gap"] = nearest[a, b]
    selected["spacing"] = spacing[a, b]
    selected["clock"] = clock[a, 2]
    selected["lineup_match"] = live[a]
    report = [
        len(time),
        int(np.isnan(clock[:, 2]).sum()),
        int(live.sum()),
        int(settled.sum()),
        len(shots),
        len(selected),
    ]
    return rows, selected, report


def run():
    directory = CACHE / "space"
    directory.mkdir(exist_ok=True)
    df = pd.read_parquet(CACHE / "chains.parquet", filters=[("season", "=", 2016)])
    shots = pd.read_parquet(CACHE / "shots.parquet")
    shot_groups = shots.groupby("game_id")
    for k, (gid, g) in enumerate(df.groupby("game_id")):
        file = CACHE / "frames" / f"{gid}.npz"
        done = directory / f"{gid}_audit.csv"
        if not file.exists() or done.exists():
            continue
        players, events, counts = geometry(file, g, shot_groups.get_group(gid))
        for name, data in [("players", players), ("shots", events)]:
            data["game_id"] = gid
            data["available_at"] = g.available_at.iloc[0]
            data["trusted"] = g.trusted.iloc[0]
            data.to_parquet(directory / f"{gid}_{name}.parquet", index=False)
        with done.open("w") as f:
            f.write(",".join(map(str, [gid, *counts])) + "\n")
        if k % 50 == 0:
            print(gid, counts, flush=True)
    names = "game_id frames missing_clock matched halfcourt attempts linked".split()
    records = [
        path.read_text().strip().split(",")
        for path in sorted(directory.glob("*_audit.csv"))
    ]
    audit = pd.DataFrame(records, columns=names)
    audit.to_csv(OUT / "geometry_audit.csv", index=False)
    print(len(audit), audit.iloc[:, 1:].astype(int).sum().to_dict())
    for name in ["players", "shots"]:
        data = pd.concat(
            [pd.read_parquet(i) for i in sorted(directory.glob(f"*_{name}.parquet"))],
            ignore_index=True,
        )
        destination = "players.parquet" if name == "players" else "linked.parquet"
        data.to_parquet(CACHE / destination, index=False)
        if name == "players":
            for col, m in zip(METRICS, EXPOSURE):
                data[col] = data[col] / data[m].replace(0, np.nan)
            data.to_csv(
                OUT / "spatial_player_games.csv", index=False, float_format="%.5f"
            )


if __name__ == "__main__":
    run()
