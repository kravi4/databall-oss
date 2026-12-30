"""Exploratory uncertainty follow-up. Fixed neighbor count, no holdout tuning."""

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from .base import B, ROOT, require
from .uncertainty import level, crps


def run():
    p = pd.read_csv(ROOT / "veteran/results/projection_players.csv")
    cols = [
        "prior_min",
        "age_input",
        "injury_games",
        "play_share",
        "role_min",
        "prior_price",
    ]
    rows = []
    forecasts = []
    sensitivity = []
    for r in (
        pd.read_csv(B / "primary.csv")
        .query("scope=='incumbent' and target in ['relocation','wins','surplus_m']")
        .itertuples()
    ):
        f = pd.read_parquet(B / f"cases/{r.target}__strict.parquet")
        if r.target == "relocation":
            used = cols
            keys = ["rid", "season", "arm", "player_id", "team_id"]
            f = f.merge(
                p[keys + ["display_name", *cols]], on=keys, how="left", validate="1:1"
            )
        else:
            from .legs import attach_legs

            f = attach_legs(f)
            used = ["lag_rate", "lag_cost", "fraction"]
        require(f.display_name.notna().all(), "player")
        for y in sorted(f.season.unique())[1:]:
            h = f[f.season == y]
            t = f[(f.season < y) & (f.label_at < h.cutoff.min())]
            if len(t) < 30:
                continue
            k = used + ["h_support", r.reference]
            v = t[k].fillna(0)
            m = v.mean()
            s = v.std().clip(lower=0.001)
            idx = (
                NearestNeighbors(n_neighbors=min(100, len(v)))
                .fit(((v - m) / s).clip(-4, 4))
                .kneighbors(
                    ((h[k].fillna(0) - m) / s).clip(-4, 4), return_distance=False
                )
            )
            for method in [r.reference, "v6_joint"]:
                resid = (t.actual - t[method]).to_numpy()
                for i, a in enumerate(h.to_dict("records")):
                    for style, z in [("all", resid), ("local", resid[idx[i]])]:
                        err = a["actual"] - a[method]
                        q = level(z, 0.10)
                        draws = a[method] + z
                        loss = 2 * q + 20 * max(0, abs(err) - q)
                        rows.append(
                            [
                                r.target,
                                y,
                                method,
                                style,
                                a["rid"],
                                a["display_name"],
                                a["team_id"],
                                a["actual"],
                                a[method],
                                a[method] - q,
                                a[method] + q,
                                float(abs(err) <= q),
                                2 * q,
                                loss,
                                crps(z, np.array([err]))[0],
                                (draws > 0).mean(),
                                draws.mean(),
                                np.sort(draws)[: int(np.ceil(0.1 * len(draws)))].mean(),
                                t.label_at.max(),
                                a["cutoff"],
                            ]
                        )
                        if (
                            style == "local"
                            and method == r.reference
                            and r.target == "surplus_m"
                        ):
                            for shift in [-2.0, 0.0, 2.0]:
                                net = draws - shift
                                sensitivity.append(
                                    [
                                        y,
                                        a["rid"],
                                        a["display_name"],
                                        shift,
                                        net.mean(),
                                        np.quantile(net, 0.10),
                                        (net > 0).mean(),
                                        np.maximum(net, 0).mean() - max(net.mean(), 0),
                                    ]
                                )
    f = pd.DataFrame(
        rows,
        columns="target season model style rid player team_id actual point lo90 hi90 covered width interval_score crps positive mean tail10 trained cutoff".split(),
    )
    require((f.trained < f.cutoff).all(), "clock")
    f.to_parquet(B / "conditional_risk.parquet", index=False)
    for key, g in f.groupby(["target", "model", "style"]):
        forecasts.append(
            [
                *key,
                len(g),
                g.covered.mean(),
                g.width.mean(),
                g.interval_score.mean(),
                g.crps.mean(),
                np.mean((g.positive - (g.actual > 0)) ** 2),
            ]
        )
    pd.DataFrame(
        forecasts,
        columns="target model style n coverage width interval_score crps brier".split(),
    ).to_csv(B / "conditional_scores.csv", index=False)
    pd.DataFrame(
        sensitivity,
        columns="season rid player cost_delta_m mean_surplus p10 positive evpi".split(),
    ).to_csv(B / "cost_scenarios.csv", index=False)


if __name__ == "__main__":
    run()
