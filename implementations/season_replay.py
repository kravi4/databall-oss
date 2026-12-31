# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0", "threadpoolctl==3.6.0", "pyarrow==20.0.0", "duckdb==1.4.3", "scikit-learn==1.8.0"]
# ///
"""Fit player profiles and issue historical model outputs to a private SQLite replay."""

import argparse, json, runpy, ast
from datetime import timedelta
from pathlib import Path
from courts import L, methods, source, require, sha, ROOT, teams, fixtures
import pandas as pd
import numpy as np


def hazard(p, coaches, out):
    import textwrap

    key = "veteran/skills_v11/coaching"
    source(key)
    code = (ROOT / "source" / (key + ".py")).read_text()
    body = textwrap.dedent(
        code[code.index("    rows = []") : code.index("def availability")]
    )
    require(not coaches.duplicated(["season", "team"]).any(), "ambiguous coach")
    names = coaches.set_index(["season", "team"]).coach.to_dict()

    def save(df, name):
        require(np.isfinite(df.select_dtypes("number")).all().all(), name)
        df.to_csv(out / (name + ".csv"), index=False)

    for y, z in p.groupby("season"):
        z.assign(source_row=z.row, trusted=z.trusted.astype(bool)).to_parquet(
            out / f"pos_{y}.parquet"
        )
    exec(
        compile(body, key, "exec"),
        dict(
            np=np,
            pd=pd,
            L=L,
            ARMS=["full", "strict"],
            V6=out / "local",
            names=names,
            csv=save,
            save=save,
        ),
    )


def profiles(p, g, out):
    profile = methods("skills_v13/features", "profile", L=L)["profile"]
    require(
        set(p.season) == set(g.season) == set(range(2015, 2027))
        and p[L].nunique(axis=1).eq(10).all(),
        "season or roster",
    )
    require(
        not p.duplicated(["game_id", "row"]).any()
        and not g.duplicated(["player_id", "game_id"]).any(),
        "duplicate observation",
    )
    require(
        g.known.isin([0, 1]).all() and p.trusted.isin([0, 1]).all(), "unknown flags"
    )
    g.known = g.known.astype(bool)
    rows = []
    edges = []
    for arm in ("full", "strict"):
        prior = None
        for y in range(2015, 2027):
            cut = pd.Timestamp(f"{y}-06-01", tz="UTC")
            z = p[(p.season == y) & (pd.to_datetime(p.available_at, utc=True) < cut)]
            if arm == "strict":
                z = z[z.trusted.astype(bool)]
            box = g[(g.season == y) & (pd.to_datetime(g.available_at, utc=True) < cut)]
            require(len(z) > 0 and len(box) > 0, "no eligible history")
            prior, e = profile(z, box, prior)
            rows.append(prior.reset_index().assign(season=y, arm=arm))
            edges.append(e.assign(season=y, arm=arm))
    pd.concat(rows).to_csv(out / "profiles.csv", index=False)
    pd.concat(edges).to_csv(out / "edges.csv", index=False)


def replay(schedule, out):
    teams(schedule, out)
    source("veteran/skills_v12/ledger")
    ledger = runpy.run_path(str(ROOT / "source/veteran/skills_v12/ledger.py"))
    scope = {k: ledger[k] for k in ("now", "time", "canonical", "sha", "issue")}
    scope.update(
        B=out,
        digest=sha,
        timedelta=timedelta,
        Path=Path,
        np=np,
        json=json,
        __file__=str(ROOT / "source/veteran/skills_v13/live.py"),
    )
    tree = source("veteran/skills_v13/live")
    nodes = [
        n
        for n in tree.body
        if getattr(n, "name", None) in ("PG", "registry", "append", "event", "predict")
    ]
    exec(compile(ast.Module(nodes, type_ignores=[]), "live", "exec"), scope)
    fit = methods("skills_v13/strength", "fit")["fit"]
    params = {}
    pending = []
    for arm in ("strict", "full"):
        a = pd.read_csv(out / f"predictions_{arm}.csv", parse_dates=["day", "closed"])
        a.home = 2 * a.home - 1
        for year in range(2019, 2027):
            z = a[a.season == year]
            train = a[(a.season < year) & (a.closed < z.day.min() - timedelta(hours=1))]
            fields = ["home", "net10", "net82", "schedule", "ou"]
            key = f"{arm}{year}h1"
            expected, params[key] = fit(train, z, fields)
            sigma = float(train.pts.std())
            for (_, row), pred in zip(z.iterrows(), expected):
                start = row.day
                clock = (start - timedelta(hours=1)).isoformat()
                eid = str(row.game_id)
                event = dict(
                    event_id=eid,
                    revision=0,
                    start=start.isoformat(),
                    eligible=True,
                    source="replay",
                    home=int(row["second"] if row.home == 1 else row["first"]),
                    away=int(row["first"] if row.home == 1 else row["second"]),
                )
                x = dict(
                    event_id=eid,
                    revision=0,
                    key=key,
                    training_snapshot=train.closed.max().isoformat(),
                    event_time=clock,
                    latest=clock,
                    ingested=clock,
                    features=dict(row[fields].astype(float).to_dict(), sigma=sigma),
                )
                pending.append((event, x, pred, row.pts, row.closed.isoformat()))
    np.savez(out / "strength.npz", **params)
    c = ledger["connect"](out / "history.sqlite")
    rows = []
    with c:
        scope["registry"](c)
        for event, x, pred, actual, closed in pending:
            scope["event"](c, event)
            uid = scope["predict"](c, x, "replay")
            body = c.execute(
                "select payload from forecasts where forecast_id=?", (uid,)
            ).fetchone()[0]
            value = json.loads(body)["challenger"]
            np.testing.assert_allclose(value, pred, atol=1e-8)
            ledger["settle"](c, uid, actual, closed)
            rows.append([x["key"], x["event_id"], value, actual])
        ledger["verify"](c)
    c.close()
    pd.DataFrame(rows, columns=["model", "game", "forecast", "actual"]).to_csv(
        out / "replay.csv", index=False
    )


def run(out, inputs):
    require(
        __debug__ and ROOT.parent not in out.parents and not out.exists(),
        "new external destination",
    )
    out.mkdir(mode=0o700)
    if not inputs:
        tables = fixtures()
        p = tables["possessions"]
        c = p[["season", "team"]].drop_duplicates().copy()
        c["coach"] = "c" + c.team.astype(str) + "_" + (c.season // 4).astype(str)
        tables["coaches"] = c
        p["league"] = 110.0
        p["oppD"] = 0.0
        g = p.melt(
            id_vars=["season", "game_id", "available_at"],
            value_vars=L,
            value_name="player_id",
        ).drop_duplicates(["game_id", "player_id"])
        rng = np.random.default_rng(3132)
        g["m"] = rng.uniform(0, 40, len(g))
        g["pra"] = rng.poisson(g.m * 0.75)
        g["known"] = True
        tables["boxes"] = g.drop(columns="variable")
        for k, v in tables.items():
            v.to_csv(out / (k + ".csv"), index=False)
    files = [
        (inputs or out) / (k + ".csv")
        for k in ("possessions", "boxes", "schedule", "coaches")
    ]
    profiles(pd.read_csv(files[0]), pd.read_csv(files[1]), out)
    hazard(pd.read_csv(files[0]), pd.read_csv(files[3]), out)
    replay(pd.read_csv(files[2]), out)
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                synthetic=inputs is None,
                inputs={p.name: sha(p) for p in files},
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
