"""Post-hoc transfer checks against the incumbent roster feature set."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ..roster import models
from .features import CACHE, OUT, KEY, profiles

STATS = ["efg", "three_rate", "assisted"]


def compare(g, reference, candidate):
    annual = (
        pd.DataFrame(
            {
                "season": g.season,
                "n": g.attempts,
                "base": g.attempts * (g.actual - g[reference]) ** 2,
                "fit": g.attempts * (g.actual - g[candidate]) ** 2,
            }
        )
        .groupby("season")
        .sum()
    )
    count = len(annual)
    w = np.random.default_rng(42).multinomial(
        count, np.full(count, 1 / count), size=10000
    )
    n, old, new = (w @ annual.to_numpy()).T
    ci = np.quantile(np.sqrt(new / n) - np.sqrt(old / n), [0.025, 0.975])
    return [
        reference,
        candidate,
        len(g),
        count,
        (annual.fit < annual.base).sum(),
        np.sqrt(annual.base.sum() / annual.n.sum()),
        np.sqrt(annual.fit.sum() / annual.n.sum()),
        *ci,
    ]


@threadpool_limits.wrap(limits=1)
def run():
    roster, tracking = profiles(models.inputs())
    shots = pd.read_parquet(CACHE / "validation.parquet")
    assert roster.rid.is_unique and roster.season.min() == 2015
    panel = roster.drop(columns="attempts").merge(
        shots.rename(columns={s: "actual_" + s for s in STATS}),
        on="rid",
        validate="one_to_many",
    )
    prior = pd.read_parquet(CACHE / "stats.parquet").query("phase=='prior'").copy()
    prior["move_date"] = pd.to_datetime(prior.move_date)
    records = []
    for (arm, effect), rows in panel.groupby(["arm", "effect"]):
        side = "own" if effect == "amp" else "opp"
        baselines = prior[prior.side == side][KEY + STATS].rename(
            columns={s: "team_" + s for s in STATS}
        )
        cases = rows.merge(baselines, on=KEY, validate="many_to_one")
        assert cases.season.min() < 2018
        for stat in STATS:
            rate = "team_" + stat
            outcome = "actual_" + stat
            feature = effect + "_" + ("three" if stat == "three_rate" else stat)
            base = [rate, *models.FEATURES, *models.EXTRA]
            for year, test in cases[cases.season >= 2018].groupby("season"):
                train = cases[
                    (cases.season < year) & (cases.label_at < test.cutoff.min())
                ]
                out = test[
                    [
                        "arm",
                        "effect",
                        "season",
                        "rid",
                        "attempts",
                        "cutoff",
                        outcome,
                        rate,
                    ]
                ].rename(columns={outcome: "actual", rate: "prior"})
                out["metric"] = stat
                out["last_training_label"] = train.label_at.max()
                out["adjusted"] = out.prior + test[feature] * (
                    1 if effect == "amp" else -1
                )
                methods = {"roster": [], "with_effect": [feature]}
                if arm == "full":
                    methods["with_effect_tracking"] = [feature, *tracking]
                weights = train.attempts / train.attempts.mean()
                for name, extra in methods.items():
                    cols = base + extra
                    scale = StandardScaler().fit(train[cols])
                    mult = np.ones(len(cols))
                    if name == "with_effect_tracking":
                        mult[-len(tracking) :] = np.sqrt(6 / len(tracking))
                    m = Ridge(alpha=0.2 * len(train)).fit(
                        scale.transform(train[cols]) * mult,
                        train[outcome],
                        sample_weight=weights,
                    )
                    out[name] = m.predict(
                        scale.transform(test[cols]).clip(-5, 5) * mult
                    )
                records.append(out)
    forecast = pd.concat(records, ignore_index=True)
    assert (forecast.last_training_label < forecast.cutoff).all()
    report = []
    for keys, sample in forecast.groupby(["arm", "effect", "metric"]):
        methods = [("prior", "adjusted"), ("roster", "with_effect")]
        if keys[0] == "full":
            methods.append(("with_effect", "with_effect_tracking"))
        for ref, candidate in methods:
            report.append([*keys, *compare(sample, ref, candidate)])
    forecast.to_csv(OUT / "transfer_forecasts.csv", index=False, float_format="%.8f")
    pd.DataFrame(
        report,
        columns="arm effect metric reference candidate cases seasons seasons_improved base_rmse new_rmse delta_low delta_high".split(),
    ).to_csv(OUT / "transfer.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
