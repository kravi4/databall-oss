"""Secondary comparisons using the newer lottery and league snapshots."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from ..expansion import benchmark as b
from ..statrapm.features import load
from ..court.evaluate import FIELDS, compare
from .evaluate import BLOCKS, ridge
from . import KEY, OUT


@threadpool_limits.wrap(limits=1)
def run():
    panel, _ = b.population()
    source = load("league_team_features")
    source["snapshot"] = pd.to_datetime(source.snapshot)
    assert (source.snapshot.isna() | (source.snapshot < source.move_date)).all()
    source = source.drop(columns="snapshot")
    prev = load("league_team_forecasts")
    fields = list(source.columns.difference(b.KEYS, sort=False))
    draft = fields[:10]
    assert draft[-1] == "pick_count"
    sets = {
        "lottery_model": draft + ["top_four", "future_value", "future_picks"],
        "league": fields,
    }
    x = panel.merge(source, on=b.KEYS, validate="one_to_one").merge(
        pd.read_csv(OUT / "team_features.csv", parse_dates=["move_date"]),
        on=KEY,
        validate="one_to_one",
    )
    context = []
    for kind in ["offseason", "claim", "signing"]:
        x[kind] = (x.mechanism == kind).astype(float)
        x[kind + "_rating"] = x[kind] * x.rolling_net
        context.extend([kind, kind + "_rating"])
    reference = pd.read_csv(OUT / "team_forecasts.csv", parse_dates=["move_date"])
    reference = reference.rename(
        columns={"quality": "draft_quality", "together": "draft_together"}
    )
    keep = ["draft", "draft_quality", "draft_together"]
    frames = []
    for (panel, season), f in prev.groupby(["panel", "season"]):
        y = "strict_target" if panel == "strict_subset" else "target"
        sub = x[x.arm == f.arm.iloc[0]]
        test = sub[sub.season == season].merge(
            f[KEY + ["actual", "league", "lottery_model"]],
            on=KEY,
            validate="one_to_one",
        )
        test = test.merge(
            reference[reference.panel == panel][KEY + keep],
            on=KEY,
            validate="one_to_one",
        )
        assert len(test) == len(f)
        np.testing.assert_allclose(test.actual, test[y], atol=1e-6)
        train = sub[(sub.season < season) & (sub.label_at < test.cutoff.min())]
        out = test[
            KEY
            + [
                "season",
                "mechanism",
                "claims",
                "cutoff",
                "actual",
                "league",
                "lottery_model",
                *keep,
            ]
        ].copy()
        out["panel"] = panel
        out["trained"] = train.label_at.max()
        for name, prior in sets.items():
            for tag, extra in {"reference": [], **BLOCKS}.items():
                val = test.rolling_net + ridge(
                    train,
                    test,
                    train[y] - train.rolling_net,
                    b.VALUE + context + prior,
                    extra,
                )
                if tag == "reference":
                    np.testing.assert_allclose(val, test[name], atol=1e-6)
                else:
                    out[name + "_" + tag] = val
        frames.append(out)
    data = pd.concat(frames, ignore_index=True)
    assert len(data) == 2229
    data.to_csv(OUT / "league_forecasts.csv", index=False, float_format="%.8f")
    rows = []
    for panel, sample in data.groupby("panel"):
        for group, g in [
            ("all", sample),
            ("original_trades", sample[sample.mechanism == "trade"]),
            ("other_arrivals", sample[sample.mechanism != "trade"]),
        ]:
            for ref in sets:
                for method in keep + [ref + "_" + name for name in BLOCKS]:
                    rows.append([panel, group, *compare(g, ref, method)])
    pd.DataFrame(rows, columns=["panel", "group", *FIELDS]).to_csv(
        OUT / "league_metrics.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    run()
