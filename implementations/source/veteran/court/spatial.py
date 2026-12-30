"""Freeze a mapping from prior production to geometry inferred from SportVU."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import CACHE, OUT, SRC
from .pairs import KEY
from .space import METRICS, EXPOSURE, ZONES

END = pd.Timestamp("2016-02-01", tz="UTC")
SPLIT = pd.Timestamp("2015-12-10", tz="UTC")
RATES = "fga fg3a fta ast reb stl blk tov pts rim deep assisted".split()


def inputs(box):
    x = box.groupby("player_id")[["minutes"] + RATES].sum()
    rates = x[RATES].mul(36).div(x.minutes + 40, axis=0)
    for v in ["fg3a", "rim", "assisted"]:
        rates[v + "_share"] = x[v] / (x.fga + 20)
    return rates, x.minutes


def actual(rows):
    y = rows.groupby("player_id")[ZONES + METRICS].sum()
    out = pd.DataFrame(
        {k: y[k] / y[v].replace(0, np.nan) for k, v in zip(METRICS, EXPOSURE)}
    )
    valid = (y.off >= 800) & (y["def"] >= 800) & (y.handling >= 40) & (y.moving >= 100)
    return out[valid].dropna(), y.off


def calibration(box, geo):
    y, support = actual(geo)
    x, mins = inputs(box)
    common = y.index.intersection(x.index[mins > 80])
    scale = StandardScaler().fit(x.loc[common])
    weight = support.loc[common].clip(upper=12000)
    train = y.loc[common]
    center = np.average(train, axis=0, weights=weight)
    model = Ridge(alpha=0.25 * len(common)).fit(
        scale.transform(x.loc[common]),
        train - center,
        sample_weight=weight / weight.mean(),
    )

    def predict(box):
        q, t = inputs(box)
        r = pd.DataFrame(
            model.predict(scale.transform(q).clip(-3, 3)),
            columns=METRICS,
            index=q.index,
        )
        return r.mul(t / (t + 100), axis=0)

    return predict, center, train - center, support


def shoot(data, arm):
    # All regressors are available before the recorded field-goal result.
    d = data.dropna(subset=["shot_distance", "shot_value"]).copy()
    train = d.available_at < SPLIT
    y = d.made.astype(int)
    pri = d[train].groupby(["shooter", "shot_value"]).made.agg(["sum", "size"])
    prior = pri.reindex(pd.MultiIndex.from_frame(d[["shooter", "shot_value"]])).fillna(
        0
    )
    # Remove the row's own label in training.
    past = (prior["sum"].to_numpy() - y * train + 15) / (
        prior["size"].to_numpy() - train.astype(int) + 35
    )
    z = pd.DataFrame(
        dict(
            prior=past,
            three=d.shot_value.eq(3).astype(int),
            dist=d.shot_distance.clip(0, 40),
            rim=d.shot_distance.le(3).astype(int),
            paint=d.shot_distance.le(9).astype(int),
            short_clock=d.clock.fillna(12).lt(5).astype(int),
            lag=d.lag,
            ball=d.ball_distance,
        )
    )
    output = d.loc[
        ~train,
        ["game_id", "action_id", "made", "opponent_gap", "shot_distance", "spacing"],
    ].copy()
    for method in ["baseline", "spatial"]:
        if method == "spatial":
            z["gap"] = d.opponent_gap.clip(0, 12)
            z["spacing"] = d.spacing
            z["tight"] = d.opponent_gap.lt(4).astype(int)
            z["gap_three"] = z.gap * z.three
        scale = StandardScaler().fit(z[train])
        m = LogisticRegression(C=0.25).fit(scale.transform(z[train]), y[train])
        output[method] = m.predict_proba(scale.transform(z[~train]))[:, 1]
    output["arm"] = arm
    b = (output.baseline - output.made.astype(float)) ** 2
    a = (output.spatial - output.made.astype(float)) ** 2
    errors = (
        pd.DataFrame({"game": output.game_id, "d": a - b, "n": 1}).groupby("game").sum()
    )
    rng = np.random.default_rng(48)
    draws = rng.multinomial(len(errors), np.ones(len(errors)) / len(errors), size=3000)
    delta, n = (draws @ errors.to_numpy()).T
    return output, [
        arm,
        len(d[train]),
        len(output),
        len(errors),
        b.mean(),
        a.mean(),
        *np.quantile(delta / n, [0.025, 0.975]),
    ]


@threadpool_limits.wrap(limits=1)
def run():
    raw = pd.read_parquet(CACHE / "players.parquet")
    linked = pd.read_parquet(CACHE / "linked.parquet")
    archive = pd.read_parquet(CACHE / "box.parquet")
    rotation = pd.read_csv(SRC / "rotation.csv", parse_dates=["move_date", "snapshot"])
    assert raw.available_at.max() < END
    summaries = []
    tests = []
    shots = []
    teams = []
    profiles = []
    for arm in ["full", "strict"]:
        h = archive[(arm == "full") | archive.trusted]
        geo = raw[(arm == "full") | raw.trusted]
        matches = linked[(arm == "full") | linked.trusted]
        forecast, result = shoot(matches, arm)
        shots.append(forecast)
        summaries.append(result)
        # Predict the later player means with no access to future locations.
        early = h[(h.season == 2016) & (h.available_at < SPLIT)]
        predict, center, direct, _ = calibration(early, geo[geo.available_at < SPLIT])
        later, observations = actual(geo[geo.available_at >= SPLIT])
        common = direct.index.intersection(later.index)
        estimated = predict(early).loc[common].to_numpy() + center
        observed = later.loc[common].to_numpy()
        repeated = direct.loc[common].to_numpy() + center

        def error(m):
            return np.sqrt(
                np.average(
                    (observed - m) ** 2, axis=0, weights=observations.loc[common]
                )
            )

        for j, tag in enumerate(METRICS):
            tests.append(
                [
                    arm,
                    tag,
                    len(common),
                    error(center)[j],
                    error(estimated)[j],
                    error(repeated)[j],
                ]
            )
        predict, center, direct, support = calibration(
            h[(h.season == 2016) & (h.available_at < END)], geo
        )
        found = direct + center
        found["arm"] = arm
        found["off_frames"] = support
        profiles.append(found.reset_index())
        raw_effect = direct.mul(
            support.loc[direct.index] / (support.loc[direct.index] + 3000), axis=0
        )
        for (year, at), part in rotation[rotation.arm == arm].groupby(
            ["season", "snapshot"]
        ):
            # Prior to closing the coordinate calibration sample all fields are neutral.
            use = at >= END
            a = h[(h.season >= year - 1) & (h.available_at < at)]
            ids = part.player_id
            arr = np.zeros((len(part), 2 * len(METRICS)))
            if use:
                direct_block = raw_effect.reindex(ids).fillna(0).to_numpy() * 2 ** (
                    -(year - 2016) / 2
                )
                synthetic = predict(a).reindex(ids).fillna(0).to_numpy()
                arr = np.column_stack([direct_block, synthetic])
            names = [tag + metric for tag in ["old_", "proxy_"] for metric in METRICS]
            matrix = pd.DataFrame(arr, columns=names, index=part.index)
            diff = matrix.mul((part.after - part.before) / 240, axis=0)
            diff["measured_min"] = part.after * ids.isin(direct.index) * int(use)
            diff["proxy_min"] = part.after * ids.isin(a.player_id) * int(use)
            tmp = (
                pd.concat([part[KEY], diff], axis=1).groupby(KEY, as_index=False).sum()
            )
            tmp["input_until"] = (
                max(a.available_at.max(), geo.available_at.max()) if use else pd.NaT
            )
            tmp["calibration_closed"] = use
            teams.append(tmp)
    for path, frame in [
        ("spatial_profiles", pd.concat(profiles)),
        ("spatial_features", pd.concat(teams)),
        (
            "shot_calibration",
            pd.DataFrame(
                summaries,
                columns="arm train_shots test_shots test_games baseline_brier geometry_brier delta_low delta_high".split(),
            ),
        ),
        (
            "geometry_validation",
            pd.DataFrame(
                tests,
                columns="arm metric players mean_rmse proxy_rmse repeat_rmse".split(),
            ),
        ),
    ]:
        frame.to_csv(OUT / (path + ".csv"), index=False)
    pd.concat(shots).to_parquet(CACHE / "shot_forecasts.parquet", index=False)


if __name__ == "__main__":
    run()
