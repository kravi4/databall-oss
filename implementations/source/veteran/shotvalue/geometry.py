"""SportVU validation and pre-February role calibration for attention."""

import duckdb
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits
from ..court.spatial import inputs
from .attention import SPLIT, END, residuals, COLS
from . import CACHE, COURT, OUT, LINE


def fit_proxy(a, box):
    x, minutes = inputs(box)
    keep = a.index[(a.n >= 3000) & (a.index.isin(x[minutes > 100].index))]
    size = a.loc[keep, "n"].clip(upper=20000)
    scale = StandardScaler().fit(x.loc[keep])
    model = Ridge(alpha=0.3 * len(keep)).fit(
        scale.transform(x.loc[keep]),
        a.loc[keep, COLS],
        sample_weight=size / size.mean(),
    )

    def predict(past):
        f, den = inputs(past)
        v = model.predict(scale.transform(f).clip(-3, 3))
        return pd.DataFrame(v, index=f.index, columns=COLS).mul(
            den / (den + 120), axis=0
        )

    return predict


def mapping(arm, box):
    a = pd.read_csv(OUT / "attention.csv").set_index("player_id")
    a = a[a.arm == arm]
    return a, fit_proxy(a, box[(box.season == 2016) & (box.available_at < END)])


def brier(frame, a, b):
    errors = (
        pd.DataFrame(
            {
                "g": frame.game_id,
                "a": (frame[a] - frame.made) ** 2,
                "b": (frame[b] - frame.made) ** 2,
                "n": 1,
            }
        )
        .groupby("g")
        .sum()
    )
    draws = np.random.default_rng(28).multinomial(
        len(errors), np.full(len(errors), 1 / len(errors)), size=5000
    )
    u, v, n = (draws @ errors.to_numpy()).T
    return [
        a,
        b,
        len(errors),
        len(frame),
        errors.a.sum() / len(frame),
        errors.b.sum() / len(frame),
        *np.quantile((v - u) / n, [0.025, 0.975]),
    ]


@threadpool_limits.wrap(limits=1)
def run():
    with duckdb.connect() as d:
        d.execute("set threads=2; set timezone='UTC'")
        cells = d.sql(f"""select player_id,cell,trusted,available_at<timestamptz '{SPLIT}' early,sum(n)::bigint n,
              sum(attention) attention,sum(pull) pull,sum(tight) tight from '{CACHE}/cells_*.parquet' group by all""").df()
    box = pd.read_parquet(COURT / "box.parquet", filters=[("season", "=", 2016)])
    shots = pd.read_parquet(COURT / "linked.parquet")
    frozen = pd.read_parquet(COURT / "shot_forecasts.parquet")
    frames = []
    tests = []
    proxy = []
    for arm in ["full", "strict"]:
        sample = cells[(arm == "full") | cells.trusted]
        early = sample[sample.early]
        ref = early.groupby("cell")[COLS + ["n"]].sum()
        g = residuals(early, ref)
        later = residuals(sample[~sample.early], ref)
        past = box[(box.available_at < SPLIT) & ((arm == "full") | box.trusted)]
        estimate = fit_proxy(g, past)(past)
        ids = (
            later[later.n >= 3000]
            .index.intersection(g[g.n >= 3000].index)
            .intersection(estimate.index)
        )
        for tag in COLS:
            q = later.loc[ids, tag]
            proxy.append(
                [
                    arm,
                    tag,
                    len(q),
                    q.corr(estimate.loc[ids, tag]),
                    np.sqrt(np.mean(q**2)),
                    np.sqrt(np.mean((q - estimate.loc[ids, tag]) ** 2)),
                    np.sqrt(np.mean((q - g.loc[ids, tag]) ** 2)),
                ]
            )
        stats = pd.read_parquet(
            CACHE / f"values_{arm}_2016.parquet",
            columns=["game_id", "action_id", *LINE, "chance", "xpts", "actor", "valid"],
        )
        z = shots[(arm == "full") | shots.trusted].merge(
            stats, on=["game_id", "action_id"], validate="one_to_one"
        )
        assert (z.actor == z.shooter).all()
        z = z.reset_index(drop=True)
        train = z.available_at < SPLIT
        pri = z[train].groupby(["shooter", "shot_value"]).made.agg(["sum", "size"])
        prior = pri.reindex(
            pd.MultiIndex.from_frame(z[["shooter", "shot_value"]])
        ).fillna(0)
        skill = (prior["sum"].to_numpy() - z.made.astype(int) * train + 15) / (
            prior["size"].to_numpy() - train.astype(int) + 35
        )
        raw = z[LINE].fillna(-1).to_numpy(dtype=np.int64)
        raw[~z.valid.to_numpy()] = -1
        peer = np.where(raw == z.shooter.to_numpy()[:, None], -1, raw)
        gsum = (
            g.reindex(peer.ravel())
            .fillna(0)[COLS]
            .to_numpy()
            .reshape(-1, 5, len(COLS))
            .sum(1)
        )
        v = pd.DataFrame(
            dict(
                prior=skill,
                three=z.shot_value.eq(3).astype(int),
                dist=z.shot_distance.clip(0, 40),
                rim=z.shot_distance.le(3).astype(int),
                paint=z.shot_distance.le(9).astype(int),
                short_clock=z.clock.fillna(12).lt(5).astype(int),
                lag=z.lag,
                ball=z.ball_distance,
                gap=z.opponent_gap.clip(0, 12),
                spacing=z.spacing,
                tight=z.opponent_gap.lt(4).astype(int),
                gap_three=z.opponent_gap.clip(0, 12) * z.shot_value.eq(3).astype(int),
            )
        )
        out = z.loc[
            ~train, ["game_id", "action_id", "shooter", "made", "shot_value", "chance"]
        ].copy()
        for name in ["geometry", "plus_quality", "plus_gravity"]:
            if name == "plus_quality":
                v["log_odds"] = np.log(z.chance / (1 - z.chance))
            if name == "plus_gravity":
                for j, field in enumerate(COLS):
                    v["peer_" + field] = gsum[:, j]
            scale = StandardScaler().fit(v[train])
            model = LogisticRegression(C=0.25).fit(
                scale.transform(v[train]), z.made[train].astype(int)
            )
            out[name] = model.predict_proba(scale.transform(v[~train]))[:, 1]
        old = (
            frozen[frozen.arm == arm]
            .set_index(["game_id", "action_id"])
            .loc[pd.MultiIndex.from_frame(out[["game_id", "action_id"]])]
        )
        np.testing.assert_allclose(out.geometry, old.spatial, atol=1e-6)
        out["arm"] = arm
        out["expected_points"] = out.shot_value * out.plus_quality
        for a, b in [
            ("geometry", "plus_quality"),
            ("plus_quality", "plus_gravity"),
            ("geometry", "plus_gravity"),
        ]:
            tests.append([arm, *brier(out, a, b)])
        frames.append(out)
    pd.concat(frames).to_csv(
        OUT / "sportvu_shots.csv", index=False, float_format="%.7f"
    )
    pd.DataFrame(
        tests,
        columns="arm reference candidate games attempts baseline_brier brier low high".split(),
    ).to_csv(OUT / "sportvu_test.csv", index=False)
    pd.DataFrame(
        proxy,
        columns="arm metric players correlation neutral_rmse inferred_rmse observed_rmse".split(),
    ).to_csv(OUT / "gravity_proxy_test.csv", index=False)


if __name__ == "__main__":
    run()
