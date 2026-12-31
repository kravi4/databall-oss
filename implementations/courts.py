# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0", "threadpoolctl==3.6.0", "pyarrow==20.0.0", "duckdb==1.4.3", "scikit-learn==1.8.0"]
# ///
"""Prepared basketball experiments on real or synthetic possessions and schedules."""

from pathlib import Path
import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"
import ast, json, argparse
from itertools import product
import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, cho_factor
from scipy.sparse import csr_matrix
from scipy.stats import t as student
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from panels import source, sha, ROOT
from replay_stats import require, check

L = [f"slot{i}" for i in range(10)]
ARMS = ["full", "strict"]


def methods(path, names, **bindings):
    env = dict(globals(), **bindings)
    tree = source("veteran/" + path)
    for name in names.split():
        (node,) = [
            n
            for n in tree.body
            if getattr(n, "name", None) == name
            or isinstance(n, ast.Assign)
            and ast.unparse(n.targets[0]) == name
        ]
        exec(compile(ast.Module([node], type_ignores=[]), path, "exec"), env)
    return env


def fixtures():
    r = np.random.default_rng(206)
    rows = []
    games = []
    for year in range(2015, 2027):
        for j in range(30):
            game = year * 100 + j
            day = f"{year}-03-{j + 1:02}"
            h = int(r.integers(2))
            sides = [j, (j + 1) % 30]
            sides.sort()
            score = r.integers(80, 130, 2)
            games.append(
                [
                    game,
                    year,
                    day,
                    *sides,
                    h,
                    *score,
                    100,
                    100,
                    *r.normal(size=7),
                    int(j % 7 != 0),
                ]
            )
            teams = [np.arange(8) + 8 * (j % 2), np.arange(8) + 8 * (1 - j % 2)]
            for k in range(30):
                team = k % 2
                if k % 6 == 0:
                    base = [r.permutation(o) for o in teams]
                slots = np.r_[base[team][:5], base[1 - team][:5]]
                three = int(r.random() < 0.36)
                loss = int(r.random() < 0.12)
                line = int(not loss and not three and r.random() < 0.18)
                make = int(not loss and r.random() < 0.48)
                rows.append(
                    [
                        year,
                        game,
                        k,
                        day,
                        j % 7 != 0,
                        team,
                        h ^ team,
                        k % 4,
                        1,
                        720 - k * 20,
                        700 - k * 20,
                        *slots,
                        make * (2 + three),
                        int(not loss and not three and not line and r.random() < 0.6),
                        three * (1 - loss),
                        loss,
                        line,
                        int(k % 4 == 1),
                        int(not loss and not make and r.random() < 0.2),
                        int(make and r.random() < 0.5),
                    ]
                )
    possessions = pd.DataFrame(
        rows,
        columns="season game_id row available_at trusted team home inbound q start_sec end_sec".split()
        + L
        + "points rim three giveaway line quick repeatshot setup".split(),
    )
    schedule = pd.DataFrame(
        games,
        columns="game_id season day first second home pts1 pts2 n1 n2 baseline candidate schedule basic adjusted net10 net82 strict".split(),
    )
    return dict(possessions=possessions, schedule=schedule)


def teams(g, out):
    check(
        g,
        "game_id",
        "season first second pts1 pts2 n1 n2 baseline candidate schedule basic adjusted net10 net82",
        "home strict",
    )
    g.day = pd.to_datetime(g.day, utc=True)
    require(
        (g["first"] < g.second).all() and (g[["n1", "n2"]] > 0).all().all(),
        "invalid game",
    )

    def save(df, name):
        df.to_csv(out / (name + ".csv"), index=False)

    for arm in ARMS:
        a = g if arm == "full" else g[g.strict == 1]
        a = a.sort_values(["day", "game_id"]).copy()
        require(
            set(a.season) == set(range(2015, 2027))
            and (a.season - a.day.dt.year).isin([0, 1]).all(),
            "season support",
        )
        a["closed"] = a.day + pd.Timedelta(days=1)
        a["arm"] = arm
        a["venue"] = 1.25 * (2 * a.home - 1)
        a["pts"] = a.pts2 - a.pts1
        sides = pd.concat(
            [
                a.assign(team=a["first"], n=a.n1, rate=a.pts1 / a.n1, home=1 - a.home),
                a.assign(team=a.second, n=a.n2, rate=a.pts2 / a.n2),
            ]
        )
        require(sides.team.nunique() == 30, "thirty teams required")
        env = methods("skills_v13/strength", "state fit", parent=lambda key: a)
        for name, h, walk in [
            ("ou", 60, False),
            ("slow", 180, False),
            ("walk", 60, True),
        ]:
            b = env["state"](sides, h, walk)
            if name == "ou":
                save(b, "states_" + arm)
            t = (
                b.sort_values(["game_id", "team"])
                .iloc[1::2]
                .set_index("game_id")
                .reindex(a.game_id)
            )
            a[name] = a.venue + (t.O + t.D - t.oppO - t.oppD).values
            if name == "ou":
                a["tempo"] = b.groupby("game_id").pace.mean().reindex(a.game_id).values
                a["pace_adj"] = a.schedule * a.tempo / 100
                a["ou_pace"] = a.ou * a.tempo / 100
        a = a[a.season >= 2018].copy()
        a["h1"] = a.basic
        a["placebo"] = a.basic
        a["shuffle"] = a.groupby("season").ou.transform(
            lambda x: x.sample(frac=1, random_state=13401).values
        )
        params = {}
        for year in range(2019, 2027):
            z = a[a.season == year]
            tr = a[(a.season < year) & (a.closed < z.day.min())]
            for name, col in [("h1", "ou"), ("placebo", "shuffle")]:
                a.loc[z.index, name], params[str(year) + name] = env["fit"](
                    tr, z, ["home", "net10", "net82", "schedule", col]
                )
        np.savez(out / (arm + ".npz"), **params)
        compare = methods("skills_v12/focus", "rng compare")["compare"]
        rows = []
        for k in "baseline candidate schedule basic adjusted ou slow walk pace_adj ou_pace placebo h1".split():
            for start in (2018, 2019):
                rows.append(
                    [
                        start,
                        k,
                        *compare(
                            a[a.season >= start], "season", "pts", "basic", k, 0.5
                        ),
                    ]
                )
        save(
            pd.DataFrame(
                rows, columns="start model n blocks base score low high p mde".split()
            ),
            "comparison_" + arm,
        )
        save(a, "predictions_" + arm)


def possession(g, out):
    design = methods("statrapm/fit", "design")["design"]
    tac = methods("skills_v6/tactics", "K solve", design=design)
    defense = methods("skills_v10/defense", "EVENT fit score")
    inverse = methods("skills_v7/states", "inverse")["inverse"]
    check(g, "game_id row", "season inbound points", "home " + " ".join(tac["K"][1:]))
    require(
        g[L].nunique(axis=1).eq(10).all()
        and g.groupby("game_id")[["trusted", "season"]].nunique().eq(1).all().all(),
        "invalid roster or game",
    )
    g.available_at = pd.to_datetime(g.available_at, utc=True)
    require(g.trusted.isin([True, False, 0, 1]).all(), "invalid trust flag")
    g.trusted = g.trusted.astype(bool)
    require(set(g.season) == set(range(2015, 2027)), "seasons")
    g["source_row"] = g.row
    require(
        g.q.ge(1).all()
        and (g.start_sec >= g.end_sec).all()
        and g.end_sec.ge(0).all()
        and g.start_sec.le(np.where(g.q <= 4, 720, 300)).all(),
        "invalid period clock",
    )
    for year, p in g.groupby("season"):
        p.to_parquet(out / f"pos_{year}.parquet", index=False)
    saves = lambda df, name: df.to_csv(out / (name + ".csv"), index=False)
    profiles = []
    losses = []
    rng = np.random.default_rng(10401)
    for arm in ARMS:
        a = g if arm == "full" else g[g.trusted]
        for y in range(2015, 2027):
            season = a[a.season == y]
            require(len(season) > 0, "missing stratum")
            if y >= 2018:
                require(season.available_at.min() > cut, "out-of-order availability")
                _, score = defense["score"](season, state, rng)
                losses.extend([[arm, y, *v] for v in score])
            cut = pd.Timestamp(f"{y}-06-01", tz="UTC")
            h = season[season.available_at < cut]
            ids = pd.Index(np.unique(h[L].values))
            require(
                len(h) > 2 * len(ids) + 2 and h.three.nunique() == 2,
                "insufficient sample",
            )
            state = defense["fit"](h)
            np.savez(
                out / f"defense_{arm}{y}.npz",
                players=ids.to_numpy(str),
                b=state[1],
                mean=state[2],
            )
            z = a[(a.season.between(y - 1, y)) & (a.available_at < cut)]
            players = pd.Index(np.unique(z[L].values))
            live = z.inbound.isin([1, 2])
            for name, v, lam in [
                ("all", z, 2500),
                ("fast", z[live], 3200),
                ("slow", z[~live], 3200),
            ]:
                require(len(v) > 0, "empty tactical stratum")
                b, n, se = tac["solve"](v, players, lam)
                np.savez(
                    out / f"tactical_{arm}_{y}_{name}.npz",
                    players=players.to_numpy(str),
                    coef=b,
                    count=n,
                    inverse_diag=se,
                    channels=tac["K"],
                )
            for i in ids:
                profiles.append([i, arm, y + 1, 15.0])
    pd.DataFrame(profiles, columns="player_id arm season load".split()).to_parquet(
        out / "profiles.parquet"
    )
    saves(
        pd.DataFrame(losses, columns=["arm", "season", "model"] + defense["EVENT"]),
        "losses",
    )
    e = methods(
        "skills_v8/states",
        "prior logistic run",
        inverse=inverse,
        design=design,
        V6=out / "v6",
        V7=out,
        B=out,
        save=saves,
    )
    e["run"]()
    feature = methods(
        "skills_v12/features",
        "actions profile",
        ALL="attack12 stop12 space12 deny12 repeat12 counter12".split(),
    )
    banks = []
    # Only the six possession-derived columns are used by dynamics.
    empty = pd.DataFrame(
        columns="known game_id team_id active pra m mid player_id".split(), dtype=float
    )
    empty["known"] = empty.known.astype(bool)
    for arm in ARMS:
        for y in range(2017, 2027):
            rows = g[
                (g.season == y - 1)
                & (g.available_at < pd.Timestamp(f"{y - 1}-06-01", tz="UTC"))
            ]
            if arm == "strict":
                rows = rows[rows.trusted]
            profile = feature["profile"](feature["actions"](rows), empty).reset_index()
            banks.append(profile.iloc[:, :7].assign(arm=arm, season=y))
    prior = pd.concat(banks, ignore_index=True)
    saves(prior, "lagged_profiles")
    from sklearn.ensemble import HistGradientBoostingRegressor
    import pickle

    dynamics = methods(
        "skills_v12/dynamics",
        "run",
        B=out,
        V6=out / "v6",
        read=lambda name: prior,
        actions=feature["actions"],
        csv=saves,
        pickle=pickle,
        HistGradientBoostingRegressor=HistGradientBoostingRegressor,
    )
    dynamics["run"]()


def run(out, inputs=None):
    require(
        __debug__ and ROOT.parent not in out.resolve().parents and not out.exists(),
        "fresh external destination required",
    )
    out.mkdir(mode=0o700)
    tables = fixtures() if inputs is None else {}
    hashes = {}
    for name, method in [("schedule", teams), ("possessions", possession)]:
        f = (inputs or out) / (name + ".csv")
        if not inputs:
            tables[name].to_csv(f, index=False)
        hashes[name] = sha(f)
        method(pd.read_csv(f), out)
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                inputs=hashes,
                runner=sha(Path(__file__)),
                archive=sha(ROOT / "SHA256SUMS"),
                synthetic=inputs is None,
            ),
            indent=2,
        )
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{sha(f)}  {f.name}\n" for f in sorted(out.iterdir()))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.out, a.inputs)
