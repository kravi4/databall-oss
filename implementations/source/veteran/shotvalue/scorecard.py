"""Retrospective comparisons on identical held-out cases. No forecasts are fit here."""

import numpy as np
import pandas as pd
from . import KEY, OUT, PRIOR
from .evaluate import BLOCKS, OLD, COURT, compare, FIELDS


def align(file, keys, reference, outcome):
    r = pd.read_csv(file).set_index(keys, verify_integrity=True)
    assert len(reference) == len(r)
    r = r.loc[reference.index]
    np.testing.assert_allclose(reference[outcome], r[outcome], atol=2e-6)
    np.testing.assert_array_equal(reference.season, r.season)
    return r


def teams():
    keys = KEY + ["panel"]
    z = pd.read_csv(OUT / "team_forecasts.csv").set_index(keys, verify_integrity=True)
    refs = {}
    for name in [
        "league",
        "franchise",
        "history",
        "cba",
        "contract",
        "roster",
        "projection",
    ]:
        prior = align(
            PRIOR / "results" / f"{name}_team_forecasts.csv", keys, z, "actual"
        )
        for col in prior.columns[prior.columns.get_loc("actual") + 1 :]:
            refs.setdefault(f"{name}.{col}", prior[col])
    for name, path, start in [
        ("court", COURT / "predictions.csv", "reference"),
        ("statrapm", OLD / "team_forecasts.csv", "stat_rapm"),
    ]:
        prior = align(path, keys, z, "actual")
        for col in prior.columns[prior.columns.get_loc(start) :]:
            refs[f"{name}.{col}"] = prior[col]
    prior = align(OUT / "league_forecasts.csv", keys, z, "actual")
    x = pd.concat([z[["season", "actual"]], pd.DataFrame(refs)], axis=1)
    for prefix, source in [("draft", z), ("lottery_model", prior), ("league", prior)]:
        for block in BLOCKS:
            x[prefix + "_" + block] = source[
                block if prefix == "draft" else prefix + "_" + block
            ]
    for panel, g in x.groupby(level="panel"):
        yield panel, "net_rating", g, list(refs), list(x.columns[2 + len(refs) :])


def players():
    keys = ["rid"]
    z = pd.read_csv(OUT / "player_forecasts.csv").set_index(keys, verify_integrity=True)
    for metric in ["actual_min", "actual_pra", "actual_stop", "actual_stocks"]:
        x = z[["season", "arm", metric]].rename(columns={metric: "actual"})
        refs = []
        for name, path in [
            ("statrapm", OLD / "player_forecasts.csv"),
            ("court", COURT / "individual_forecasts.csv"),
        ]:
            prior = align(path, keys, z, metric)
            assert (prior.arm == x.arm).all()
            for col in prior.columns:
                if col.endswith("_" + metric):
                    ref = name + "." + col.removesuffix("_" + metric)
                    x[ref] = prior[col]
                    refs.append(ref)
        for block in BLOCKS:
            x[block] = z[block + "_" + metric]
        for arm, g in x.groupby("arm"):
            yield arm, metric, g, refs, list(BLOCKS)


def run():
    rows = []
    for panel, metric, g, refs, extras in [*teams(), *players()]:
        # Tracking variants unavailable throughout a strict panel are omitted.
        refs = [key for key in refs if not g[key].isna().all()]
        assert np.isfinite(g[["actual", *refs, *extras]]).all().all()
        champion = g[refs].sub(g.actual, axis=0).pow(2).mean().idxmin()
        for candidate in extras:
            rows.append([panel, metric, *compare(g, champion, candidate)])
    pd.DataFrame(rows, columns=["panel", "metric", *FIELDS]).to_csv(
        OUT / "scorecard.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    run()
