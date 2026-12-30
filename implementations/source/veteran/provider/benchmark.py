"""Matched expanding-window experiments. No package result is used as a target."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from ..expansion import benchmark as base
from ..shotvalue import KEY, OUT as REF
from ..shotvalue.evaluate import inputs, models, BLOCKS
from ..statrapm.features import load
from ..returns.base import load as assets
from .build import OUT

GROUPS = {
    "injury": ["out_history", "recent_out_history"],
    "market": ["spread_history", "margin_error", "game_total"],
    "shots": ["chance", "conversion"],
    "props": ["prop_level", "prop_change"],
}
ALL = sum(GROUPS.values(), [])
RUNS = {"incumbent": [], **GROUPS, "combined": ALL}


def features():
    a = pd.read_parquet(OUT / "features.parquet")
    assert (a.latest_source.isna() | (a.latest_source < a["at_time"])).all()
    a["out_history"] = np.log1p(a.outs)
    a["recent_out_history"] = np.log1p(a.recent_outs)
    a["spread_history"] = a.expected_margin
    a["margin_error"] = a.surprise
    a["game_total"] = a.total_line
    a["chance"] = (a.expected - a.attempts) / (a.attempts + 100)
    a["conversion"] = (a.scored - a.expected) / (a.attempts + 100)
    a["prop_level"] = a.pra_line
    a["prop_change"] = a.recent_line - a.pra_line
    a["move_date"] = a["at_time"].dt.tz_localize(None).astype("datetime64[ns]")
    return a


def added(train, test, cols):
    # Train-only centering. An unavailable field contributes exactly zero.
    if not cols:
        return np.empty((len(train), 0)), np.empty((len(test), 0))
    z = train[cols]
    keep = z.columns[(z.count() >= 10) & (z.std() > 1e-7)]

    def transform(x):
        return ((x[keep] - z[keep].mean()) / z[keep].std()).fillna(0).clip(
            -4, 4
        ).to_numpy() * min(1, (4 / len(cols)) ** 0.5)

    return transform(train), transform(test)


def fit(tr, te, cols, y, kind, tracking=()):
    scale = StandardScaler().fit(tr[cols + list(tracking)])

    def matrix(x):
        v = scale.transform(x[cols + list(tracking)])
        if kind == "player" and x is te:
            v = v.clip(-5, 5)
        if tracking:
            v[:, len(cols) :] *= np.sqrt(6 / len(tracking))
        return v

    u, v = matrix(tr), matrix(te)
    alpha = {"player": len(tr) * 0.2, "team": len(tr), "value": 40}[kind]
    for name, new in RUNS.items():
        a, b = added(tr, te, new)
        m = Ridge(alpha=alpha, fit_intercept=kind != "team").fit(
            np.column_stack([u, a]), y
        )
        yield name, m.predict(np.column_stack([v, b]))


def attach(x, feat, kind, ident):
    r = feat[feat.kind == kind].rename(columns={"rowid_key": ident})
    keys = ["arm", "season", ident]
    out = x.merge(r[keys + ALL + ["at_time"]], on=keys, validate="one_to_one")
    assert (
        len(x) == len(out)
        and (out["at_time"] <= out["cutoff" if kind == "player" else "day"]).all()
    )
    return out


def record(te, target, actual, ref, preds, latest, panel, keys):
    np.testing.assert_allclose(ref, preds["incumbent"], atol=2e-6, rtol=0)
    f = te[["season", *keys]].copy()
    f["panel"] = panel
    f["metric"] = target
    f["actual"] = np.asarray(actual)
    f["trained_through"] = latest
    for k, v in preds.items():
        f[k] = v
    for label, cols in GROUPS.items():
        f[label + "_seen"] = te[cols[0]].notna()
    f["all_seen"] = f[[k + "_seen" for k in GROUPS]].all(axis=1)
    return f


def teams(a):
    data, _ = base.population()
    prior = load("league_team_features").drop(columns="snapshot")
    draft = list(prior.columns.difference(base.KEYS, sort=False))[:10]
    lottery = draft + ["top_four", "future_value", "future_picks"]
    old = pd.read_csv(REF / "league_forecasts.csv", parse_dates=["move_date"])
    frozen = pd.read_csv(REF / "team_forecasts.csv", parse_dates=["move_date"])
    old = old.merge(
        frozen[KEY + ["panel", "finishing_only", "trade_trained"]],
        on=KEY + ["panel"],
        validate="one_to_one",
    )
    shot = pd.read_csv(REF / "team_features.csv", parse_dates=["move_date"])
    x = data.merge(prior, on=base.KEYS, validate="one_to_one").merge(
        shot[KEY + ["finishing"]], on=KEY, validate="one_to_one"
    )
    p = a[a.kind == "player"]
    cols = [k for k in ALL if k not in GROUPS["market"]]
    agg = p.groupby(KEY, as_index=False)[cols].mean()
    x = x.merge(agg, on=KEY, how="left", validate="one_to_one").merge(
        a[a.kind == "team"][KEY + GROUPS["market"]], on=KEY, validate="one_to_one"
    )
    assert len(x) == len(data)
    context = []
    for k in ["offseason", "claim", "signing"]:
        x[k] = x.mechanism.eq(k).astype(float)
        x[k + "_rating"] = x[k] * x.rolling_net
        context.extend([k, k + "_rating"])
    for (panel, y), fold in old.groupby(["panel", "season"]):
        sub = x[x.arm == fold.arm.iloc[0]]
        target = "strict_target" if panel == "strict_subset" else "target"
        te = sub[sub.season == y].merge(
            fold[
                KEY
                + [
                    "actual",
                    "lottery_model_finishing_only",
                    "finishing_only",
                    "trade_trained",
                ]
            ],
            on=KEY,
            validate="one_to_one",
        )
        assert len(te) == len(fold)
        np.testing.assert_allclose(te.actual, te[target], atol=1e-6)
        tr = sub[(sub.season < y) & (sub.label_at < te.cutoff.min())]
        strict = panel == "strict_subset"
        cols = base.VALUE + context + (draft if strict else lottery) + ["finishing"]
        preds = {
            k: te.rolling_net.to_numpy() + v
            for k, v in fit(tr, te, cols, tr[target] - tr.rolling_net, "team")
        }
        ref = te.finishing_only if strict else te.lottery_model_finishing_only
        trade = tr[tr.mechanism == "trade"]
        for k, v in fit(
            trade, te, base.VALUE, trade[target] - trade.rolling_net, "team"
        ):
            if k == "incumbent":
                np.testing.assert_allclose(
                    te.trade_trained, te.rolling_net + v, atol=2e-6, rtol=0
                )
            if k == "combined":
                preds["trade_augmented"] = te.rolling_net.to_numpy() + v
        yield record(
            te,
            "net_rating",
            te.actual,
            ref,
            preds,
            tr.label_at.max(),
            panel,
            ["move_date", "team_id", "cutoff", "mechanism", "trade_trained"],
        )


def players(a):
    x, tracking = inputs()
    x = attach(x, a, "player", "rid")
    old = pd.read_csv(REF / "player_forecasts.csv").set_index(
        "rid", verify_integrity=True
    )
    fields = ["actual_min", "actual_pra", "actual_stop", "actual_stocks"]
    for (arm, y), te in x[x.season >= 2018].groupby(["arm", "season"]):
        tr = x[
            (x.arm == arm)
            & (x.season < y)
            & (x.label_at < te.cutoff.min())
            & ~x.released
        ]
        ref = old.loc[te.rid]
        np.testing.assert_allclose(ref[fields], te[fields], atol=1e-6)
        for block, indices in [("mix_only", [0, 1, 3]), ("direct", [2])]:
            preds = {}
            for k, v in fit(
                tr,
                te,
                models.FEATURES + models.EXTRA + BLOCKS[block],
                tr[fields],
                "player",
                tracking if arm == "full" else [],
            ):
                v[:, [0, 1, 3]] = v[:, [0, 1, 3]].clip(0)
                v[te.released.to_numpy()] = 0
                preds[k] = v
            for i in indices:
                col = fields[i]
                yield record(
                    te,
                    col,
                    te[col],
                    ref[block + "_" + col],
                    {k: v[:, i] for k, v in preds.items()},
                    tr.label_at.max(),
                    arm,
                    [
                        "rid",
                        "player_id",
                        "move_date",
                        "cutoff",
                        "mechanism",
                        "released",
                    ],
                )


def values(a):
    x = attach(assets("players"), a, "value", "leg")
    cols = "lag_rate lag_cost prior_n mpg pra assists rebounds expanded slot rights strength origin_strength trade_size summer draft fraction".split()
    x[cols] = x[cols].fillna(0)
    for (arm, y), te in x[x.season >= 2018].groupby(["arm", "season"]):
        tr = x[(x.arm == arm) & (x.season < y) & (x.year_end < te.day.min())]
        wins = dict(
            fit(tr.dropna(subset=["added"]), te, cols, tr.added.dropna(), "value")
        )
        price = dict(
            fit(tr.dropna(subset=["charge"]), te, cols, tr.charge.dropna(), "value")
        )
        surplus = {
            k: (wins[k] / 25 - price[k].clip(0)) * te.cap.to_numpy() / 1e6 for k in RUNS
        }
        for metric, actual, ref, pred in [
            ("wins", te.added, te.projected, wins),
            ("surplus_m", te.surplus / 1e6, te.model_surplus / 1e6, surplus),
        ]:
            yield record(
                te,
                metric,
                actual,
                ref,
                pred,
                tr.year_end.max(),
                arm,
                ["leg", "player_id", "day", "trade_id"],
            ).dropna(subset=["actual"])


@threadpool_limits.wrap(limits=1)
def main():
    a = features()
    for fn in [teams, players, values]:
        out = pd.concat(fn(a), ignore_index=True)
        out.to_csv(OUT / (fn.__name__ + ".csv"), index=False)
        print(fn.__name__, len(out), flush=True)


if __name__ == "__main__":
    main()
