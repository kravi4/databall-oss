"""Sensitivity checks on the substitution design and predictive shrinkage."""

import pandas as pd
import numpy as np
from .events import OUT, YEARS, require


def main():
    swaps = pd.concat(
        [pd.read_parquet(OUT / f"swaps_{y}.parquet").assign(season=y) for y in YEARS],
        ignore_index=True,
    )
    z = swaps[swaps.matched].copy()
    require(
        (z.incoming != z.outgoing).all() and z.effect.notna().all(), "matched pairs"
    )
    z["once"] = ~z.duplicated(["game_id", "control"], keep=False)
    z["earlier"] = z.control < z.source_row
    rows = []
    for arm, g in [("full", z), ("strict", z[z.trusted])]:
        for case, data in [
            ("all", g),
            ("unique_control", g[g.once]),
            ("prior_control", g[g.earlier]),
        ]:
            # Whole seasons preserve observations with reused control windows.
            table = data.groupby("season").agg(
                n=("effect", "size"),
                effect=("effect", "sum"),
                placebo=("placebo", "sum"),
            )
            require(len(table) == 12, "year support")
            w = np.random.default_rng(4180).multinomial(12, np.ones(12) / 12, 10000)
            for name in ["effect", "placebo"]:
                series = table[name].to_numpy()
                draws = (w @ series) / (w @ table.n.to_numpy())
                rows.append(
                    [
                        arm,
                        case,
                        name,
                        len(data),
                        data.game_id.nunique(),
                        series.sum() / len(data),
                        *np.quantile(draws, [0.025, 0.975]),
                        (series < 0).sum(),
                    ]
                )
    pd.DataFrame(
        rows,
        columns="arm design contrast n games mean low high seasons_negative".split(),
    ).to_csv(OUT / "causal.csv", index=False)
    # Predict independent half B from A. Marginal error on the same supported players.
    p = pd.read_parquet(OUT / "profiles.parquet")
    p = p[p.half >= 0].copy()
    p["realized"] = p.attribution * (p.on + 500) / p.on
    keys = ["season", "arm", "player_id"]
    pair = (
        p[p.half == 0]
        .merge(
            p[p.half == 1][keys + ["realized"]],
            on=keys,
            validate="1:1",
            suffixes=("", "_next"),
        )
        .dropna(subset=["realized_next", "latent", "attribution"])
    )
    rows = []
    for (year, arm), h in pair.groupby(["season", "arm"]):
        for m in ["latent", "attribution", "realized"]:
            rows.append(
                [
                    year,
                    arm,
                    m,
                    len(h),
                    h[m].corr(h.realized_next),
                    np.sqrt(((h[m] - h.realized_next) ** 2).mean()),
                ]
            )
    pd.DataFrame(
        rows, columns="season arm predictor n correlation rmse".split()
    ).to_csv(OUT / "measurement.csv", index=False)


if __name__ == "__main__":
    main()
