# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0", "threadpoolctl==3.6.0", "pyarrow==20.0.0", "duckdb==1.4.3", "scikit-learn==1.8.0"]
# ///
"""Replay archived acquisition estimators on prepared point-in-time cases."""

from pathlib import Path
import argparse, json, textwrap, pickle
from courts import require, methods, ROOT, sha, source
from panels import choice
import numpy as np
import pandas as pd
from scipy.special import logit, softmax, logsumexp
from scipy.stats import rankdata, norm, t as student
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge

U = "avail10 trend10 start10 fatigue10 continuity10".split()
Q = "chance active rate covariance elasticity usage_response feedback volatility".split()
PHASES = ["deadline", "draft", "offseason", "other"]


def fragment(key, first, last, **env):
    key = "veteran/" + key
    source(key)
    s = (ROOT / "source" / (key + ".py")).read_text()
    i = s.index(first)
    block = textwrap.dedent(s[i : s.index(last, i)])
    scope = dict(globals(), **env)
    exec(compile(block, key, "exec"), scope)
    return scope


def fixture():
    rng = np.random.default_rng(505)
    n = 12 * 40
    y = np.repeat(np.arange(2015, 2027), 40)
    i = np.arange(n)
    m = rng.uniform(9, 32, n) * (i % 7 != 0)
    a = rng.uniform(12, 28, n)
    x = pd.DataFrame(
        dict(
            season=y,
            rid=i,
            team_id=i % 40 // 10,
            player_id=i % 40,
            phase=np.array(PHASES)[i % 4],
            move=(i % 3 == 0).astype(int),
            minutes=a,
            pra=a * 0.7,
            shots=a * 0.4,
            played=rng.random(n),
            sd=rng.uniform(1, 8, n),
            trend=rng.normal(size=n),
            m=m,
            y=m * rng.uniform(0.4, 1, n),
            u=m * rng.uniform(0.2, 0.6, n),
            surplus=rng.normal(0, 4, n),
            positive=rng.uniform(0.1, 0.9, n),
            mu=rng.normal(size=n),
            scale=rng.uniform(1, 6, n),
            lag_cost=rng.random(n),
        )
    )
    x["cutoff"] = [f"{k}-01-01" for k in y]
    x["label_at"] = [f"{k}-05-01" for k in y]
    x["new"] = x.move
    x["anchor"] = x.minutes
    x["before"] = x.minutes
    x["after"] = x.minutes + rng.normal(size=n)
    x["shift10"] = x.after - x.before
    x["role_min"] = x.after
    x["budget"] = x.after.clip(0, 48)
    x["k_load"] = x.pra
    x["actions"] = x.pra
    for k in ["v8_joint", "v9_joint", "v10_joint", "opponent.resolved_raw"]:
        x[k] = x.pra + rng.normal(size=n)
    for k in ["partial", "specialist", "shared", "route"]:
        x[k] = x.minutes + rng.normal(size=n)
    for k in U + Q + ["k_play", "k_time", "k_hurt"]:
        x[k] = rng.random(n)
    return x


def run(out, inputs):
    require(
        __debug__ and not out.exists() and ROOT.parent not in out.parents,
        "fresh external destination",
    )
    out.mkdir(mode=0o700)
    f = (inputs or out) / "cases.csv"
    if not inputs:
        fixture().to_csv(f, index=False)
    data = (
        pd.read_csv(f, parse_dates=["cutoff", "label_at"])
        .sort_values(["season", "rid"])
        .reset_index(drop=True)
    )
    require(
        data.rid.is_unique
        and set(data.season) == set(range(2015, 2027))
        and data.move.isin([0, 1]).all()
        and data.phase.isin(PHASES).all()
        and (data.label_at > data.cutoff).all()
        and data.m.between(0, 48).all()
        and not data.isna().any().any()
        and np.isfinite(data.select_dtypes("number")).all().all(),
        "invalid case or publication clock",
    )
    trial = methods("skills_v6/trials", "X nuisance pseudo")
    trials = []
    for year in range(2018, 2027):
        h = data[data.season == year].copy()
        t = data[(data.season < year) & (data.label_at < h.cutoff.min())]
        require(
            t.move.value_counts().reindex([0, 1], fill_value=0).min() >= 20,
            "insufficient trial history",
        )
        p, u, v = trial["nuisance"](t, h, trial["X"], ["y", "m"])
        h["propensity"] = p
        h["trained"] = t.label_at.max()
        for j, k in enumerate(("y", "m")):
            h["dr_" + k] = trial["pseudo"](
                h[k], h.move, p.clip(0.02, 0.98), u[:, j], v[:, j]
            )
        trials.append(h[["rid", "season", "trained", "propensity", "dr_y", "dr_m"]])
    pd.concat(trials).to_csv(out / "trial.csv", index=False)
    a = data.copy()
    fragment(
        "skills_v8/combined",
        '        a["adjusted"] = a.actions.copy()',
        "        scoring.panel(",
        a=a,
    )
    a[["rid", "actions", "raw", "adjusted", "y"]].to_csv(
        out / "corrections.csv", index=False
    )
    common = dict(B=out, arm="prepared")
    g = data.assign(actual=data.m)
    fragment(
        "skills_v10/rotation",
        "        names = [",
        "        for key, h in g.groupby(TEAM)",
        g=g,
        TEAM=["season", "team_id"],
        **common,
    )
    g.loc[g.season >= 2019, ["rid", "direct", "reserve", "stack", "through10"]].to_csv(
        out / "minutes.csv", index=False
    )
    dist = []
    fragment(
        "skills_v10/economics",
        '        g["label"] =',
        "        g = g[g.season >= 2020]",
        g=data.assign(actual=data.surplus),
        score=methods("skills_v8/risk", "score")["score"],
        rng=np.random.default_rng(10404),
        dist=dist,
        **common,
    )
    pd.DataFrame(dist).to_csv(out / "risk.csv", index=False)
    j = data.assign(inc=data.actions, closed=data.label_at)
    fragment(
        "skills_v9/joint",
        '            f["actual"] = f.y',
        "            a.panel(",
        f=j,
        cols=["inc", "role_min", *Q],
        rng=np.random.default_rng(9401),
        horizon=25,
        **common,
    )
    j = j[j.season >= 2019]
    np.testing.assert_allclose(j.paired - j.independent, j.cov9, atol=1e-8)
    j[
        [
            "rid",
            "closed_train",
            "prob9",
            "shared",
            "paired",
            "independent",
            "adaptive",
            "count",
            "copula",
            "integrated",
            "direct",
            "cov9",
            "y",
        ]
    ].to_csv(out / "paired.csv", index=False)
    file = choice(out, inputs / "023.csv" if inputs else None)
    menus = pd.read_csv(
        file, dtype={k: str for k in ("leg", "arm", "team_id", "src")}
    ).sort_values(["arm", "season", "leg", "team_id"])
    m = methods(
        "intelligence/choice", "FIELDS fit", softmax=softmax, logsumexp=logsumexp
    )

    def emit(df, name):
        df.to_csv(out / (name + ".csv"), index=False)

    fragment(
        "skills_v12/market",
        "    f = options()",
        "    d = ROOT /",
        B=out,
        options=lambda: menus,
        save=emit,
        csv=emit,
        fit=m["fit"],
        FIELDS=m["FIELDS"],
    )
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                synthetic=inputs is None,
                inputs=[sha(f), sha(file)],
                runner=sha(Path(__file__)),
                archive=sha(ROOT / "SHA256SUMS"),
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
