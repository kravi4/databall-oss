# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0", "threadpoolctl==3.6.0", "pyarrow==20.0.0", "duckdb==1.4.3", "scikit-learn==1.8.0"]
# ///
"""Run public statistical experiments from prepared menus and game cells."""

import argparse, ast, hashlib, json, os
from pathlib import Path

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np
import pandas as pd
import duckdb
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
METRICS = ["cut", "dunk", "layup", "lob", "rim"]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(key):
    p = ROOT / "source" / (key + ".py")
    expected = {
        k: v
        for v, k in (
            line.split("  ") for line in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
    }
    if sha(p) != expected[str(p.relative_to(ROOT))]:
        raise ValueError(key)
    return ast.parse(p.read_text())


def execute(tree, env):
    exec(compile(tree, "public-method", "exec"), env)


def choice(out, file):
    tree = source("veteran/intelligence/choice")
    tree.body = [
        n
        for n in tree.body
        if getattr(n, "name", "") in ("fit", "run")
        or isinstance(n, ast.Assign)
        and ast.unparse(n.targets[0]) == "FIELDS"
    ]
    env = dict(
        np=np,
        pd=pd,
        softmax=softmax,
        logsumexp=logsumexp,
        minimize=minimize,
        threadpool_limits=threadpool_limits,
        RESULTS=out,
        options=lambda: x,
    )
    execute(tree, env)
    fields = env["FIELDS"]
    if file is None:
        r = np.random.default_rng(23)
        rows = []
        for leg in range(240):
            y = 2015 + leg // 20
            a = r.normal(size=(29, len(fields)))
            named = (r.random(29) < 0.05).astype(int)
            best = np.argmax(a[:, 0] + 0.7 * a[:, 1] + 0.4 * named + r.gumbel(size=29))
            for k, row in enumerate(a):
                rows.append(
                    [
                        leg,
                        "full",
                        y,
                        leg,
                        f"{y}-02-01",
                        ["deadline", "offseason", "draft"][leg % 3],
                        k,
                        f"T{k}",
                        leg,
                        29,
                        int(k == best),
                        named[k],
                        *row,
                    ]
                )
        file = out / "023.csv"
        pd.DataFrame(
            rows,
            columns="leg arm season trade_id day phase team_id abbr player_id src chosen named".split()
            + fields,
        ).to_csv(file, index=False)
    x = pd.read_csv(
        file, dtype={k: str for k in ["leg", "arm", "team_id", "src"]}
    ).sort_values(["arm", "season", "leg", "team_id"])
    assert x.notna().all().all() and np.isfinite(x[fields]).all().all()
    assert (
        x.chosen.isin([0, 1]).all()
        and x.named.isin([0, 1]).all()
        and (x.src != x.team_id).all()
    )
    g = x.groupby(["arm", "leg"])
    assert (
        g.size().eq(29).all()
        and g.team_id.nunique().eq(29).all()
        and g.chosen.sum().eq(1).all()
    )
    assert (
        g[["season", "day", "src", "phase", "trade_id", "player_id"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert set(x.season) == set(range(2015, 2027))
    env["run"]()
    z = pd.read_parquet(out / "intel_choices.parquet")
    np.testing.assert_allclose(
        z.groupby(["arm", "leg"])[["deadline", "expanded", "news"]].sum(), 1
    )
    return file


def games(out):
    r = np.random.default_rng(65)
    n = 23075
    i = np.arange(n)
    season = 2015 + i % 12
    idx = np.repeat(i, 20)
    game = np.tile(np.repeat(np.arange(10), 2), n)
    arm = np.tile([0, 1], n * 10)
    g = pd.DataFrame(
        dict(
            id=idx,
            season=season[idx],
            i=idx // 12 % 50,
            j=100 + idx // 12 // 50,
            team=idx // 12 % 30,
            comp="regular",
            tier="strict",
            game_id=season[idx] * 100000 + idx // 12 % 30 * 100 + game,
            fold=game,
            k=1,
            arm=arm,
            n=r.integers(10, 24, len(idx)),
        )
    )
    for key in METRICS:
        rate = 0.01 + r.uniform(0, 0.065, n)[idx] + arm * r.uniform(0, 0.025, n)[idx]
        g[key] = r.binomial(g.n, rate)
    g.loc[g.season == 2015, "cut"] = 0
    file = out / "observations.parquet"
    g.to_parquet(file, index=False)
    return file


def league(out, file, fit):
    if file is None:
        file = games(out)
    data = pd.read_parquet(file)
    key = ["id", "game_id", "k"]
    dims = ["season", "i", "j", "team", "comp", "tier"]
    assert (
        data.notna().all().all()
        and data.groupby("id")[dims].nunique().eq(1).all().all()
    )
    assert data.groupby("game_id").fold.nunique().eq(1).all()
    assert (
        set(data.season) == set(range(2015, 2027)) and data.fold.isin(range(10)).all()
    )
    assert (
        (data.i != data.j).all()
        and data.k.ge(1).all()
        and data.n.gt(0).all()
        and data.arm.isin([0, 1]).all()
    )
    for k in ["n", "k", *METRICS]:
        assert (
            np.isfinite(data[k]).all()
            and data[k].ge(0).all()
            and (data[k] % 1 == 0).all()
        )
    assert (
        not data.duplicated(key + ["arm"]).any()
        and data.groupby(key).size().eq(2).all()
    )
    ids = data[["id"] + dims].drop_duplicates()
    assert len(ids) == 23075 and not ids.duplicated(dims).any()
    ids.assign(
        m01=0,
        m02=0,
        srcname=ids.i.astype(str),
        dstname=ids.j.astype(str),
        coach="unknown",
        mass=0,
    ).to_csv(out / "ids.csv", index=False)
    data["m"] = data.groupby(key).n.transform("min")
    obs = data[["id", "game_id", "fold", "m"]].copy()
    for k in METRICS:
        for arm in (0, 1):
            obs[k + str(arm)] = data[k] * data.m / data.n * (data.arm == arm)
    obs["mass"] = obs.pop("m") / 2
    obs.groupby(["id", "game_id", "fold"], as_index=False).sum().to_parquet(
        out / "game0.parquet", index=False
    )
    db = duckdb.connect(config={"threads": 1})
    env = dict(
        __name__="__main__",
        connect=lambda: db,
        out=out,
        hashlib=hashlib,
        metrics=METRICS,
        v=out,
        d=out,
        np=np,
        pd=pd,
        q=db.execute,
    )

    def save(df, name):
        df.to_csv(out / (name + ".csv"), index=False, float_format="%.10g")

    env["save"] = save

    def numerical(key):
        # Local inputs only. Exclude the archive's private project imports.
        tree = source("basketball_intelligence/" + key)
        assert isinstance(tree.body[0], ast.ImportFrom) and tree.body[0].module in [
            "base",
            "common",
        ]
        tree.body = tree.body[1:]
        # "family" is a reserved alias in DuckDB 1.4. Preserve the column name.
        if key == "bi20/search":
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    node.value = node.value.replace(
                        "count(*) family,", 'count(*) AS "family",'
                    )
        execute(tree, env.copy())

    numerical("bi20/search")
    if fit:
        for year, frame in data.groupby("season"):
            frame.to_parquet(out / f"cell{year}.parquet", index=False)
        numerical("bi21/fit")
        numerical("bi21/rank")
        ranks = pd.read_csv(out / "locked.csv")
        test = pd.read_parquet(out / "search.parquet")
        rows = []
        for method, g in [("overall", test), ("mag_rank", test)] + [
            (
                m,
                ranks.merge(
                    test[["id", "metric", "repeated"]],
                    on=["id", "metric"],
                    validate="1:1",
                ),
            )
            for m in ["global_nb", "balanced", "adaptive", "bare"]
        ]:
            for k in (10, 50, 100, 500):
                z = g.dropna(subset=[method]).nsmallest(k, method)
                rows.append([method, k, len(z), z.repeated.sum(), z.repeated.mean()])
        pd.DataFrame(
            rows, columns="method k available repeated precision".split()
        ).to_csv(out / "held.csv", index=False)
    db.close()
    return file


def history(out, file):
    if file is None:
        r = np.random.default_rng(38)
        leg = np.repeat(np.arange(720), 4)
        pid = leg * 4 + np.tile(np.arange(4), 720)
        y = 2015 + leg // 60
        winner = leg * 4 + np.repeat(r.integers(4, size=720), 4)
        same = pid == winner
        g = pd.DataFrame(
            dict(
                leg=leg,
                pid=pid,
                season=y,
                package_id=leg // 2,
                candidate_id=winner,
                exact_name=r.random(len(leg)) < 0.2 + 0.55 * same,
                suffix=r.random(len(leg)) < 0.4,
                sim=np.clip(r.normal(0.8 + 0.1 * same, 0.08), 0, 1),
                gap=r.integers(250, size=len(leg)),
                origin_ok=r.random(len(leg)) < 0.3 + 0.5 * same,
                last_teams=r.integers(1, 3, len(leg)),
                support=r.integers(1, 45, len(leg)),
                move_date=pd.to_datetime([f"{v}-02-01" for v in y]),
            )
        )
        file = out / "038.parquet"
        g.to_parquet(file, index=False)
    g = pd.read_parquet(file)
    edge = ["leg", "season", "package_id", "candidate_id", "move_date"]
    edges = g[edge].drop_duplicates()
    assert edges.leg.is_unique and not g.duplicated(["leg", "pid"]).any()
    assert g.drop(columns="candidate_id").notna().all().all()
    assert g.sim.between(0, 1).all() and g.gap.ge(0).all() and g.support.ge(0).all()
    assert (
        set(g.season) == set(range(2015, 2027))
        and g.groupby("package_id").season.nunique().eq(1).all()
    )
    with duckdb.connect(config={"threads": 1}) as db:
        db.register("trade_edges", edges)
        db.register("identity_candidates", g.drop(columns=edge[1:]))
        env = {}
        execute(source("warehouse/history_ab/models"), env)
        env["model"](db, out)
    return file


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id", choices=["023", "038", "065", "068"])
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    if not __debug__ or ROOT.parent in out.parents or out.exists() or "'" in str(out):
        p.error("use fresh external path without quotes and enable assertions")
    out.mkdir(mode=0o700)
    file = (
        history(out, a.inputs)
        if a.id == "038"
        else choice(out, a.inputs)
        if a.id == "023"
        else league(out, a.inputs, a.id == "068")
    )
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                id=a.id,
                mode="own" if a.inputs else "synthetic",
                input_sha256=sha(file),
                source_sha256=sha(ROOT / "SHA256SUMS"),
                runner=sha(Path(__file__)),
            ),
            indent=2,
        )
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{sha(f)}  {f.name}\n" for f in sorted(out.iterdir()))
    )
