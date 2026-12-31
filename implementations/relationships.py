# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0", "threadpoolctl==3.6.0", "pyarrow==20.0.0", "duckdb==1.4.3", "scikit-learn==1.8.0"]
# ///
"""Public prepared tables for the archived descriptive and transfer estimators."""

import argparse, ast, json
from pathlib import Path
from courts import require, ROOT, sha, source
import numpy as np
import pandas as pd
import duckdb
from scipy.special import expit, logit
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

METRICS = ["cut", "dunk", "layup", "lob", "rim"]


def generate(path):
    pairs = []
    shots = []
    rows = []
    rng = np.random.default_rng(61)
    for yr in range(2015, 2027):
        for game in range(14):
            gid = yr * 100 + game
            for i in range(10):
                j = (i + 1) % 10
                p, q = rng.binomial(23, [0.16, 0.14])
                pairs.append(
                    [
                        yr,
                        1,
                        "regular_season",
                        "strict",
                        i,
                        j,
                        gid,
                        23,
                        23,
                        2 * p,
                        2 * q,
                        p,
                        q,
                        0,
                        0,
                        1,
                    ]
                )
                z = 1 + (game + i) % 6
                shots.append(
                    [
                        yr,
                        gid,
                        i,
                        j,
                        1,
                        2 if z < 4 else 3,
                        z,
                        z * 3,
                        int(game < 2),
                        i % 4,
                        int(rng.random() < 0.45),
                        "regular_season",
                        "strict",
                    ]
                )
        for m in METRICS:
            for i in range(10):
                rows.append(
                    [
                        len(rows),
                        yr,
                        m,
                        i,
                        (i + 1) % 10,
                        1 + i % 2,
                        "coach" + str(yr // 4),
                        "G",
                        "F",
                        rng.normal(),
                        300 + i,
                        "regular_season",
                        "strict",
                    ]
                )
    for name, r, cols in [
        ("pairs", pairs, "season team comp tier i j game_id n1 n0 p1 p0 s1 s0 u1 u0 k"),
        (
            "attempts",
            shots,
            "season game_id action_id j team_id v z cell late family hit comp tier",
        ),
        (
            "investigations",
            rows,
            "id season metric i j team coach ir jr deltaf mf comp tier",
        ),
    ]:
        pd.DataFrame(r, columns=cols.split()).to_csv(
            path / (name + ".csv"), index=False
        )


def archived(name, start, end):
    key = "basketball_intelligence/" + name
    tree = source(key)
    text = (ROOT / "source" / (key + ".py")).read_text()
    first = text.index(start)
    last = text.index(end, first + 1)
    code = text[first:last]
    return compile(code, key, "exec")


def run(out, inputs):
    require(
        __debug__
        and not out.exists()
        and ROOT.parent not in out.parents
        and "'" not in str(out),
        "fresh external directory without apostrophes",
    )
    out.mkdir(mode=0o700)
    if not inputs:
        generate(out)
    parent = inputs or out
    db = duckdb.connect(config={"threads": 1})
    q = db.execute
    tables = {}
    for name in ("attempts", "pairs", "investigations"):
        file = parent / (name + ".csv")
        tables[name] = sha(file)
        a = pd.read_csv(file)
        require(
            set(a.season) == set(range(2015, 2027))
            and not a.isna().any().any()
            and np.isfinite(a.select_dtypes("number")).all().all(),
            "complete twelve-season records required",
        )
        if name == "attempts":
            require(
                not a.duplicated(["game_id", "action_id"]).any()
                and a.z.isin(range(7)).all()
                and a.v.isin([2, 3]).all()
                and a.hit.isin([0, 1]).all(),
                "shot identity or zone",
            )
        elif name == "pairs":
            require(
                (a.i != a.j).all()
                and a.filter(regex="^[npsu][01]$").ge(0).all().all()
                and not a.duplicated(
                    ["season", "team", "comp", "tier", "i", "j", "game_id", "k"]
                ).any(),
                "one row per pair/game/role count",
            )
        else:
            require(
                a.id.is_unique
                and a.metric.isin(METRICS).all()
                and (a.i != a.j).all()
                and (a.mf > 0).all(),
                "transfer rows",
            )
        db.register("frame", a)
        q(f"create table {name} as from frame")
        db.unregister("frame")
    env = dict(
        globals(),
        parent=parent,
        d=out,
        out=out,
        db=db,
        q=q,
        metrics=METRICS,
        save=lambda df, name: df.to_csv(out / (name + ".csv"), index=False),
    )
    key = "basketball_intelligence/bi17/analyze"
    source(key)
    sql = (
        (ROOT / "source" / (key + ".py"))
        .read_text()
        .split("create table games as select ", 1)[1]
        .split('"""', 1)[0]
    )
    q(
        "create table games as select "
        + sql.replace("{keys}", "season,team,comp,tier,i,j")
    )
    require(
        not q(
            "from stats where mass>least(a,b) or (not matched_ok and m01 is not null)"
        ).fetchone(),
        "support",
    )
    q("from stats order by all").df().to_csv(out / "rates.csv", index=False)
    exec(
        archived("bi18/shots", "for k,fields,prior,n in", 'q(f"""copy (from attempts'),
        env,
    )
    q("create view allshots as from attempts")
    exec(archived("bi19/shooting", "def fit(", 'q(f"create view cases'), env)
    exec(archived("bi22/transfer", "x=pd.read_csv", "f=pd.read_csv"), env)
    exec(archived("bi22/transfer", "def scores(", "loss=[]"), env)
    pred = env["pred"].assign(zero=0)
    require(pred.id.is_unique and len(pred) > 0, "held-out predictions")
    np.savez_compressed(out / "ridge.npz", **env["states"])
    loss = [
        r
        for k, g in pred.groupby("metric")
        for r in env["scores"](k, g, ["zero", "players", "no_pair", "full"])
    ]
    pd.DataFrame(loss, columns=["metric", "model", "n", "rmse"]).to_csv(
        out / "scores.csv", index=False
    )
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                synthetic=inputs is None,
                inputs=tables,
                archive=sha(ROOT / "SHA256SUMS"),
                runner=sha(Path(__file__)),
            ),
            indent=2,
        )
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir()))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.out.resolve(), a.inputs)
