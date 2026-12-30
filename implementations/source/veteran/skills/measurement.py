"""Measurement validation. Do not assign NBA identities to uncalibrated screen tracks."""

from pathlib import Path
import gzip
import json
import tempfile
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from veteran.tracking.geometry import sample
from veteran.validation.snapshot import require
from .profiles import NAMES, ARMS, BRIDGE


def screens(file, out):
    with gzip.open(file, "rt") as f:
        meta = json.loads(next(f))
        rows = [json.loads(line) for line in f]
    require(meta["schema"] == "screen-v1", "unexpected video export")
    tracks = {}
    audit = []
    for stamp, boxes in rows:
        people = [b for b in boxes if b[1] == 0]
        ids = [b[0] for b in people]
        valid = 0
        continued = 0
        for i, _, x, y, r, b, c in people:
            valid += int(0 <= x < r <= 1 and 0 <= y < b <= 1 and 0 <= c <= 1)
            continued += int(i in tracks and stamp - tracks[i] < 0.6)
            tracks[i] = stamp
        audit.append(
            [
                meta["game_id"],
                stamp,
                len(ids),
                valid,
                len(ids) - len(set(ids)),
                continued,
                False,
            ]
        )
    a = pd.DataFrame(
        audit,
        columns="game_id second people valid_boxes duplicate_ids continued court_ready".split(),
    )
    require(a.second.is_monotonic_increasing, "clock reversal")
    a.to_csv(out / "screen_audit.csv", index=False)


def coordinates(root, out):
    """Repeat every twentieth game from coordinates, then perturb locations by 0.5 ft per axis."""
    data = pd.read_parquet(root / "var/tracking/geometry.parquet")
    require(
        data.game_id.nunique() == 631
        and not data.duplicated(["game_id", "player_id"]).any(),
        "geometry keys",
    )
    chains = pd.read_parquet(
        root / "var/court/chains.parquet", filters=[("season", "=", 2016)]
    ).groupby("game_id")
    rng = np.random.default_rng(4180)
    audit = []
    with tempfile.TemporaryDirectory() as tmp:
        for key in sorted(data.game_id.unique())[::20]:
            file = root / f"var/court/frames/{key}.npz"
            g = chains.get_group(key)
            original = sample(file, g).set_index("player_id").sort_index()
            recorded = data[data.game_id == key].set_index("player_id").sort_index()
            require(original.index.equals(recorded.index), "coordinate identities")
            np.testing.assert_allclose(
                original[["attention", "offball"]],
                recorded[["attention", "offball"]],
                atol=1e-6,
            )
            with np.load(file, allow_pickle=False) as frames:
                fields = {k: frames[k] for k in frames.files}
            xy = fields["xy"]
            ids = fields["ids"][:, :, 1]
            valid = (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(axis=1) & (
                ids > 0
            ).all(axis=1)
            bounds = ((xy >= 0) & (xy <= [94, 50])).all((1, 2))
            fields["xy"] = xy + rng.normal(0, 0.5, size=xy.shape)
            perturbed = Path(tmp) / file.name
            np.savez(perturbed, **fields)
            noisy = sample(perturbed, g).set_index("player_id")

            def value(x):
                return x.attention / x.offball.where(x.offball >= 60)

            error = (value(original) - value(noisy)).dropna()
            audit.append(
                [
                    key,
                    bool(g.trusted.iloc[0]),
                    len(xy),
                    valid.sum(),
                    bounds.sum(),
                    original.offball.sum(),
                    noisy.offball.sum(),
                    len(error),
                    error.abs().mean(),
                    (error**2).mean(),
                ]
            )
    pd.DataFrame(
        audit,
        columns="game_id trusted frames ten_unique in_bounds offball perturbed matched_players jitter_mae jitter_mse".split(),
    ).to_csv(out / "tracking_audit.csv", index=False)
    linked = pd.read_parquet(root / "var/court/linked.parquet")
    linked.groupby("trusted").agg(
        linked=("shooter", "size"),
        games=("game_id", "nunique"),
        lineup_match=("lineup_match", "sum"),
        median_abs_lag=("lag", lambda x: x.abs().median()),
        p95_abs_lag=("lag", lambda x: x.abs().quantile(0.95)),
        p95_ball_distance=("ball_distance", lambda x: x.quantile(0.95)),
    ).to_csv(out / "alignment.csv")
    # Rank by disagreement or timing for a second reviewer. Random examples stay separate.
    sample_frames = []
    for trusted, x in linked.groupby("trusted"):
        x = x.copy()
        x["risk"] = x.lag.abs() + x.ball_distance / 3
        random = x.sample(n=min(25, len(x)), random_state=4180)
        hard = x.drop(random.index).nlargest(25, "risk")
        sample_frames.extend(
            [random.assign(stratum="random"), hard.assign(stratum="timing_or_distance")]
        )
    queue = pd.concat(sample_frames)[
        ["game_id", "action_id", "q", "remaining", "stratum", "trusted"]
    ]
    for col in [
        "reviewer_1",
        "reviewer_2",
        "identity_ok",
        "clock_error",
        "assignment",
        "adjudication",
    ]:
        queue[col] = None
    queue.to_csv(out / "review_queue.csv", index=False)
    screens(root / "var/footage/basketball.jsonl.gz", out)
    return data


def attention(g):
    z = g.groupby("player_id")[["attention", "offball"]].sum()
    return (z.attention / z.offball).where(z.offball >= 250).dropna().rename("observed")


def gravity(profiles, geo, out):
    """2015 shooting covariates to 2016 off-ball attention. Mask forecasts before the bridge closes."""
    profiles = profiles.copy()
    profiles["gravity"] = np.nan
    checks = []
    reliability = []
    for arm in ARMS:
        g = geo if arm == "full" else geo[geo.trusted]
        boundary = g.available_at.sort_values().iloc[len(g) // 2]
        early = attention(g[g.available_at < boundary])
        late = attention(g[g.available_at >= boundary])
        repeated = pd.concat([early, late], axis=1).dropna()
        reliability.append(
            [
                arm,
                len(repeated),
                repeated.iloc[:, 0].corr(repeated.iloc[:, 1]),
                (repeated.iloc[:, 0] - repeated.iloc[:, 1]).abs().mean(),
                str(boundary),
            ]
        )
        seed = profiles.query(
            "arm==@arm and season==2015 and half==-1 and snapshot.dt.month==8",
            engine="python",
        )
        seed = seed[seed.on >= 300].set_index("player_id")[BRIDGE]
        require(len(seed) > 0 and seed.index.is_unique, "bridge seed missing")
        for fold in range(5):
            train = seed.join(early, how="inner")
            train = train[(train.index % 5) != fold]
            test = seed.join(late, how="inner")
            test = test[(test.index % 5) == fold]
            require(
                len(train) > 50 and not set(test.index) & set(train.index),
                "gravity overlap",
            )
            fit = make_pipeline(StandardScaler(), Ridge(alpha=0.2 * len(train)))
            fit.fit(train[BRIDGE], train.observed)
            guess = fit.predict(test[BRIDGE])
            checks.extend(
                zip(
                    [arm] * len(test),
                    test.index,
                    [fold] * len(test),
                    test.observed,
                    [train.observed.mean()] * len(test),
                    guess,
                )
            )
            use = (
                (profiles.arm == arm)
                & (profiles.snapshot > boundary)
                & (profiles.player_id % 5 == fold)
                & (profiles.on >= 300)
            )
            profiles.loc[use, "gravity"] = fit.predict(profiles.loc[use, BRIDGE])
    test = pd.DataFrame(
        checks, columns="arm player_id fold observed neutral prediction".split()
    )
    test.to_csv(out / "gravity_holdout.csv", index=False)
    pd.DataFrame(
        reliability,
        columns="arm players repeat_correlation repeat_mae boundary".split(),
    ).to_csv(out / "attention_repeat.csv", index=False)
    return profiles


def reliability(profiles, out):
    scores = []
    summaries = []
    for (year, arm), g in profiles.groupby(["season", "arm"]):
        z = g[(g.half == -1) & (g.snapshot.dt.month == 8)]
        half = g[g.half >= 0]
        for metric in NAMES:
            pair = half.pivot(index="player_id", columns="half", values=metric).dropna()
            n = len(pair)
            v = z[metric].dropna()
            summaries.append([year, arm, metric, len(z), len(v), v.mean(), v.std()])
            if n < 3:
                continue
            x, y = pair[0], pair[1]
            r = x.corr(y)
            scores.append(
                [
                    year,
                    arm,
                    metric,
                    n,
                    r,
                    2 * r / (1 + r) if r >= 0 else np.nan,
                    np.sqrt(np.mean((x - y) ** 2) / 2),
                    x.corr(y, method="spearman"),
                ]
            )
    pd.DataFrame(
        scores,
        columns="season arm metric players split_r projected_parallel_reliability typical_error rank_r".split(),
    ).to_csv(out / "reliability.csv", index=False)
    pd.DataFrame(
        summaries, columns="season arm metric players measured mean sd".split()
    ).to_csv(out / "coverage.csv", index=False)
    profiles[profiles.half == -1].to_parquet(out / "profiles.parquet", index=False)
