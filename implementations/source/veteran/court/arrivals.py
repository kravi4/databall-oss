"""Backtest whether the projected context improves individual production."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from ..roster import models
from ..statrapm.features import profiles
from . import OUT, CACHE, SRC
from .pairs import KEY, TAGS
from .evaluate import compare, FIELDS, fit, features, SIM, SPATIAL, OLD


def partner_rates():
    p = pd.read_parquet(CACHE / "pairs.parquet")
    cols = [s + t for s in ["off_", "allowed_"] for t in TAGS]
    z = p[cols].mul(p.after_min, axis=0)
    z["n"] = p.after_min
    parts = [
        pd.concat([p[KEY], p[c].rename("player_id"), z], axis=1)
        for c in ["first_id", "second_id"]
    ]
    u = pd.concat(parts).groupby(KEY + ["player_id"]).sum()
    names = ["partner_" + c for c in cols]
    f = u[cols].div(u.n + 24, axis=0)
    f.columns = names
    return f.reset_index(), names


@threadpool_limits.wrap(limits=1)
def run():
    x, tracking = profiles(models.inputs())
    rates, partners = partner_rates()
    d = features()
    extra = partners + SIM + SPATIAL + OLD
    x = x.merge(
        rates, on=KEY + ["player_id"], how="left", validate="many_to_one"
    ).merge(d[KEY + SIM + SPATIAL + OLD], on=KEY, how="left", validate="many_to_one")
    x[extra] = x[extra].fillna(0)
    targets = ["actual_min", "actual_pra", "actual_stop", "actual_stocks"]
    forecasts = []
    for (arm, year), test in x[x.season >= 2018].groupby(["arm", "season"]):
        train = x[
            (x.arm == arm)
            & (x.season < year)
            & (x.label_at < test.cutoff.min())
            & ~x.released
        ]
        out = test[
            ["rid", "season", "arm", "mechanism", "display_name", "cutoff", "released"]
            + targets
        ].copy()
        out["last_label"] = train.label_at.max()
        for name, fields in [("roster", []), ("partners", partners), ("all", extra)]:
            y = fit(
                train,
                test,
                train[targets],
                models.FEATURES + models.EXTRA,
                fields,
                tracking if arm == "full" else [],
                True,
            )
            y[:, [0, 1, 3]] = np.maximum(y[:, [0, 1, 3]], 0)
            y[test.released.to_numpy()] = 0.0
            out[[name + "_" + target for target in targets]] = y
        forecasts.append(out)
    panel = pd.concat(forecasts, ignore_index=True)
    frozen = pd.read_csv(SRC / "player_forecasts.csv").set_index("rid")
    rows = []
    for arm, g in panel.groupby("arm"):
        prev = "tracking_" if arm == "full" else "existing_"
        for t in targets:
            np.testing.assert_allclose(
                g["roster_" + t], frozen.loc[g.rid, prev + t], atol=1e-6
            )
            for label, m in [
                ("all", g),
                ("active", g[~g.released]),
                ("trade", g[g.mechanism == "trade"]),
            ]:
                for tag in ["partners", "all"]:
                    rows.append(
                        [
                            arm,
                            t,
                            label,
                            *compare(
                                m.assign(actual=m[t]), "roster_" + t, tag + "_" + t
                            ),
                        ]
                    )
    panel.to_csv(OUT / "individual_forecasts.csv", index=False, float_format="%.8f")
    pd.DataFrame(rows, columns=["arm", "target", "group", *FIELDS]).to_csv(
        OUT / "individual_metrics.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    run()
