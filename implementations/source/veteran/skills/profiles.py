"""Build adjusted profiles using only available events and disjoint shot types."""

import numpy as np
import pandas as pd
from veteran.statrapm.fit import design, normal, estimate, LINE
from veteran.validation.snapshot import require

NAMES = ["redistribution", "opportunity", "gravity", "elasticity", "portability"]
BRIDGE = [
    "usage",
    "three_volume",
    "assisted_three_volume",
    "three_accuracy",
    "rim_volume",
]
YEARS = range(2015, 2027)
ARMS = ["full", "strict"]


def zones(e):
    three = e.three.eq(True).to_numpy(bool)
    return three, e.rim.eq(True).to_numpy(bool) & ~three


def clean(e, year):
    e = e.loc[e.shot.eq(True)].copy()
    ids = e[LINE].fillna(-1).to_numpy(np.int64)
    ok = (
        (ids.min(1) > 0)
        & (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(1)
        & (ids[:, :5] == e.actor.fillna(-1).to_numpy()[:, None]).any(1)
    )
    ok &= (
        e[["three", "rim", "made_points", "available_at", "trusted"]]
        .notna()
        .all(axis=1)
        .to_numpy()
    )
    e["collision"] = e.three.eq(True) & e.rim.eq(True)
    audits = []
    for arm in ARMS:
        take = e.trusted.to_numpy(bool) if arm == "strict" else np.ones(len(e), bool)
        audits.append(
            [
                year,
                arm,
                e.loc[take, "game_id"].nunique(),
                take.sum(),
                sum(take & ok),
                e.loc[take & ok, "collision"].sum(),
            ]
        )
    e = (
        e[ok]
        .sort_values(["available_at", "game_id", "action_id"])
        .reset_index(drop=True)
    )
    e["triple"], e["inside"] = zones(e)
    e["half"] = e.game_id.map({g: i % 2 for i, g in enumerate(e.game_id.unique())})
    return e, audits


def games(e):
    """One row per player and game on offense. Attempts and points exclude free throws."""
    ids = e[LINE[:5]].to_numpy(np.int64)
    own = ids == e.actor.to_numpy()[:, None]
    three = e.triple.to_numpy()[:, None]
    frame = pd.DataFrame(
        dict(
            game=np.repeat(pd.factorize(e.game_id)[0], 5),
            player=ids.ravel(),
            shots=own.ravel(),
            points=(own * e.made_points.to_numpy(float)[:, None]).ravel(),
            threes=(own & three).ravel(),
            assisted_three=(
                own & three & e.assisted.eq(True).to_numpy(bool)[:, None]
            ).ravel(),
            made_three=(own & three & (e.made_points.to_numpy()[:, None] == 3)).ravel(),
            rim=(own & e.inside.to_numpy()[:, None]).ravel(),
            peer_three=(~own & three).ravel(),
            on=1,
        )
    )
    t = (
        e[["game_id", "available_at", "trusted", "half"]]
        .drop_duplicates("game_id")
        .reset_index(drop=True)
    )
    g = (
        frame.groupby(["game", "player"], sort=False)
        .sum()
        .reset_index()
        .join(t, on="game")
    )
    require(g.shots.sum() == len(e) and g.on.sum() == 5 * len(e), "shooting accounting")
    return g.rename(columns={"player": "player_id"})


def role(g):
    # The weighted within-player regression is descriptive. Load and points share a game.
    h = g.copy()
    x = h.shots / h.on
    h["wx"] = x * h.shots
    h["wxx"] = x * h.wx
    h["xy"] = x * h.points
    high = (h.peer_three >= 0.34 * (h.on - h.shots)) & (h.on > h.shots)
    for key, take in [("high", high), ("low", (~high) & (h.on > h.shots))]:
        h[key + "_exposure"] = h.on * take
        h[key + "_value"] = (h.points - 1.06 * h.shots) * take
    u = h.groupby("player_id").sum(numeric_only=True)
    f = u.shots.replace(0, np.nan)
    cov = u.xy - u.wx * u.points / f
    var = (u.wxx - u.wx**2 / f).clip(lower=0)
    u["elasticity"] = (10 * cov / (var + 5)).where((u.shots >= 60) & (var > 0.05))
    u["portability"] = np.minimum(
        100 * u.high_value / (u.high_exposure + 300),
        100 * u.low_value / (u.low_exposure + 300),
    ).where(u[["high_exposure", "low_exposure"]].min(axis=1) >= 100)
    u["usage"] = u.shots / u.on
    u["three_volume"] = u.threes / u.on
    u["assisted_three_volume"] = u.assisted_three / u.on
    u["three_accuracy"] = (u.made_three + 17.5) / (u.threes + 50)
    u["rim_volume"] = u.rim / u.on
    return u[
        ["elasticity", "portability", "high_exposure", "low_exposure", "on", "shots"]
        + BRIDGE
    ]


def build_window(e, g, arm, season, dates, half):
    """Common design with distinct shooter, four peers and five negative defender indicators."""
    if arm == "strict":
        e = e[e.trusted]
        g = g[g.trusted]
    if half >= 0:
        e = e[e.half == half]
        g = g[g.half == half]
    e = e.sort_values("available_at", kind="stable")
    ids, idx = np.unique(e[LINE].to_numpy(np.int64), return_inverse=True)
    k = len(ids)
    idx = idx.reshape(-1, 10)
    shooter = np.searchsorted(ids, e.actor.to_numpy(np.int64))
    home = e.home.to_numpy(float)
    y = e[["triple", "inside", "assisted"]].fillna(False).to_numpy(float)
    start = 0
    for cutoff in dates:
        stop = e.available_at.searchsorted(cutoff)
        if not stop:
            continue
        if start < stop:
            s = slice(start, stop)
            x = design(idx[s], k, home[s], shooter[s])
            gram, rhs = normal(x, y[s])
            if start == 0:
                G, B = gram, rhs
            else:
                G += gram
                B += rhs
            start = stop
        coef = estimate(G, B, k, 3)
        z = role(g[g.available_at < cutoff]).reindex(ids)
        # Standardized shot values are explicit scenario assumptions.
        for j, label in enumerate(["peer", "defense"]):
            block = coef[j * k : (j + 1) * k]
            n = G.diagonal()[j * k : (j + 1) * k]
            z[label + "_attempts"] = n
            for i, zone in enumerate(["three", "rim", "assisted"]):
                z[label + "_" + zone] = np.where(n >= 100, block[:, i], np.nan)
        z["redistribution"] = 0.26 * z.defense_three + 0.48 * z.defense_rim
        z["opportunity"] = z.peer_three + z.peer_rim
        z = z[z.on.notna() | (z.defense_attempts > 0)].reset_index(names="player_id")
        z["snapshot"] = cutoff
        z["arm"] = arm
        z["season"] = season
        z["half"] = half
        z["latest"] = e.available_at.iloc[stop - 1]
        require(z.latest.max() < cutoff, "late shot")
        yield z


def profiles(root, out):
    requests = pd.concat(
        [
            pd.read_parquet(root / p, columns=["season", "snapshot"])
            for p in [
                "var/tracking/predictions.parquet",
                "veteran/nbafeeds/baseline/rotation.parquet",
            ]
        ]
    )
    # Extra calendars for actual acquisition dates, including offseason cases.
    roster = pd.read_csv(
        root / "veteran/results/roster_players.csv", usecols=["season", "move_date"]
    )
    roster["snapshot"] = pd.to_datetime(roster.move_date.str[:7] + "-01", utc=True)
    requests = pd.concat([requests, roster[requests.columns]]).drop_duplicates()
    all_rows = []
    audits = []
    last = None
    old_g = None
    for year in YEARS:
        y, a = clean(
            pd.read_parquet(root / f"var/statrapm/events_{year}.parquet"), year
        )
        audits += a
        g = games(y)
        dates = sorted(
            set(requests.loc[requests.season == year, "snapshot"])
            | {pd.Timestamp(f"{year}-08-01", tz="UTC")}
        )
        both = pd.concat([last, y], ignore_index=True) if last is not None else y
        histories = pd.concat([old_g, g], ignore_index=True) if old_g is not None else g
        for arm in ARMS:
            all_rows.extend(build_window(both, histories, arm, year, dates, -1))
            for half in [0, 1]:
                all_rows.extend(build_window(y, g, arm, year, [dates[-1]], half))
        print("measured", year, len(y), flush=True)
        last, old_g = y, g
    pd.DataFrame(
        audits, columns="season arm games attempts matched overlap".split()
    ).to_csv(out / "shot_audit.csv", index=False)
    result = pd.concat(all_rows, ignore_index=True)
    result["snapshot"] = pd.to_datetime(result.snapshot, utc=True)
    require(
        not result.duplicated(["player_id", "arm", "season", "snapshot", "half"]).any(),
        "profile duplicates",
    )
    result.to_parquet(out / "raw_profiles.parquet", index=False)
    return result
