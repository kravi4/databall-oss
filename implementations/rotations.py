# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0", "threadpoolctl==3.6.0", "pyarrow==20.0.0", "duckdb==1.4.3", "scikit-learn==1.8.0"]
# ///
"""Prepared roster experiments with archived rotation, risk and possession methods."""

import argparse, json, textwrap
from pathlib import Path
from courts import methods, require, ROOT, sha
from itertools import product
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler

RATE = "weight turnover foul three p2 p3 pft continuation prevention".split()
FEATURES = ["anchor", "age", "incoming"]


def demo():
    rng = np.random.default_rng(7301)
    rows = []
    for year in range(2015, 2027):
        for team in range(8):
            anchor = rng.dirichlet(np.ones(10) * 12) * 240
            anchor = np.minimum(anchor, 47)
            raw = (anchor + rng.normal(0, 6, 10)).clip(8, 36)
            raw[rng.integers(10)] = 0
            while raw.max() / raw.sum() > 0.2:
                raw = np.minimum(raw, raw.sum() * 0.19)
            for i, m in enumerate(raw / raw.sum() * 240):
                rates = [
                    rng.uniform(0.5, 2),
                    0.12,
                    0.09,
                    rng.uniform(0.1, 0.6),
                    rng.uniform(0.41, 0.64),
                    0.35,
                    0.77,
                    0.21,
                    0.16,
                ]
                rows.append(
                    [
                        year,
                        team,
                        i,
                        anchor[i],
                        rng.integers(21, 36),
                        int(i == 9),
                        m,
                        (m - 20) * 0.35 + rng.normal(0, 5),
                        *rates,
                    ]
                )
    return pd.DataFrame(
        rows,
        columns=["season", "team", "player", *FEATURES, "actual", "surplus", *RATE],
    )


def integrations(players, cycle):
    rows = []
    for version in (9, 10, 11):
        path = f"skills_v{version}/integrate"
        scope = methods(path, "normalize model", cycle=cycle)
        source = (ROOT / "source/veteran" / (path + ".py")).read_text()
        part = source[
            source.index("                m = np.tile") : source.index(
                "                rows.append",
                source.index("                m = np.tile"),
            )
        ]
        run = compile(textwrap.dedent(part), path, "exec")
        rng = np.random.default_rng(version * 1000 + 403)
        for (season, team), g in players.groupby(["season", "team"]):
            a = g.sort_values("incoming").copy()
            a["chance"] = a.active
            a["active"] = a.expected / a.chance
            a["volatility"] = 5.0
            roster = a.anchor.iloc[:-1]
            require(
                roster.gt(0).sum() >= 5 and a.chance.gt(0).all(), "insertion support"
            )
            env = dict(scope, a=a, x=a[RATE].values, roster=roster, rng=rng)
            exec(run, env)
            for mask, y in env["vals"].items():
                rows.append(
                    [
                        version,
                        season,
                        team,
                        str(mask),
                        len(y),
                        y.mean(),
                        y.std(),
                        y.std() / np.sqrt(len(y)),
                    ]
                )
    return pd.DataFrame(
        rows, columns="version season team switches draws effect sd mcse".split()
    )


def fit(data):
    g = data.sort_values(["season", "team", "player"]).reset_index(drop=True)
    require(
        np.isfinite(
            g[
                ["season", "team", "player", *FEATURES, "actual", "surplus", *RATE]
            ].values
        ).all()
        and not g.duplicated(["season", "team", "player"]).any(),
        "numeric complete unique players",
    )
    require(
        set(g.season) == set(range(2015, 2027)) and g.incoming.isin([0, 1]).all(),
        "season and arrival flags",
    )
    require(
        g.anchor.between(0, 48).all()
        and g.actual.between(0, 48).all()
        and (g.weight > 0).all()
        and g[RATE[1:]].ge(0).all().all()
        and g[RATE[1:]].le(1).all().all()
        and g.continuation.le(0.45).all(),
        "invalid rates or minutes",
    )
    units = g.groupby(["season", "team"])
    require(
        np.allclose(units.actual.sum(), 240)
        and units.size().min() >= 6
        and units.incoming.sum().eq(1).all(),
        "expected one arrival per complete team",
    )
    route = methods("skills_v7/routing", "capped")["capped"]
    rot = methods("skills_v8/rotation", "project lineups hurdle")
    risk = methods("skills_v8/risk", "gaussian score")
    sim = methods(
        "skills_v9/simulate",
        "cycle unit allocation draw",
        project=rot["project"],
        lineups=rot["lineups"],
    )
    designs = methods(
        "validation/score", "designs", product=product, lru_cache=lru_cache
    )["designs"]
    compare = methods("skills_v9/calibration", "losses", designs=designs)["losses"]
    rng = np.random.default_rng(7401)
    std = norm.ppf((np.arange(400) + 0.5) / 400)
    players = []
    scenarios = []
    scores = []
    for season in range(2018, 2027):
        train = g[g.season < season]
        hold = g[g.season == season].copy()
        require(
            (train.actual > 0).nunique() == 2,
            "need inactive and active players in history",
        )
        hold["expected"], hold["active"] = rot["hurdle"](train, hold, FEATURES)
        scale = StandardScaler().fit(train[FEATURES])
        mu, sigma = risk["gaussian"](
            scale.transform(train[FEATURES]),
            train.surplus.values,
            scale.transform(hold[FEATURES]),
        )
        for (rid, row), m, s in zip(hold.iterrows(), mu, sigma):
            for method, draws in [
                ("v8", m + s * std),
                ("empirical", train.surplus.values),
            ]:
                scores.append(
                    dict(
                        season=season,
                        rid=rid,
                        player=row.player,
                        team=row.team,
                        method=method,
                        **risk["score"](draws, np.ones(len(draws)), row.surplus, rng),
                    )
                )
        for team, block in hold.groupby("team"):
            b = block.copy()
            lock = b.incoming.values == 1
            m = b.expected.values
            b["projected"] = rot["project"](m, np.ones(len(b), bool))
            target = b.anchor.values[lock].sum()
            v = b.anchor.values.copy()
            v[~lock] = route(np.maximum(m[~lock], 0.001), 240 - target)
            require(
                abs(v.sum() - 240) < 1e-6 and v[lock].sum() == target, "arrival budget"
            )
            b["balanced"] = v
            players.append(b)
            a = b[RATE].values
            u = rng.random((1000, 36, 7))
            for arm in ("balanced", "projected"):
                minutes = b[arm].values
                _, w = sim["allocation"](minutes, a)
                value = w @ sim["cycle"](a)
                y = sim["draw"](a, w, u)
                scenarios.append(
                    [
                        season,
                        team,
                        arm,
                        value[0] / (1 - value[1]),
                        y.mean(),
                        y.std(ddof=1) / np.sqrt(len(y)),
                    ]
                )
    s = pd.DataFrame(scores)
    contrasts = [
        r for v in ["crps", "brier", "logloss"] for r in compare(s, v, "prepared")
    ]
    return dict(
        players=pd.concat(players),
        insertions=integrations(pd.concat(players), sim["cycle"]),
        risk=s,
        possessions=pd.DataFrame(
            scenarios, columns="season team arm analytic sampled se".split()
        ),
        contrasts=pd.DataFrame(
            contrasts,
            columns="stage method loss n reference estimate lower upper wins p_flip".split(),
        ),
    )


def run(out, inputs):
    require(
        __debug__ and ROOT.parent not in out.parents and not out.exists(),
        "new external output required",
    )
    out.mkdir(mode=0o700)
    f = inputs or out / "rosters.csv"
    if inputs is None:
        demo().to_csv(f, index=False)
    tables = fit(pd.read_csv(f))
    for k, t in tables.items():
        require(np.isfinite(t.select_dtypes("number")).all().all(), k)
        t.to_csv(out / (k + ".csv"), index=False)
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                synthetic=inputs is None,
                input=sha(f),
                runner=sha(Path(__file__)),
                archive=sha(ROOT / "SHA256SUMS"),
                outputs={k: sha(out / (k + ".csv")) for k in tables},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.out.resolve(), a.inputs)
