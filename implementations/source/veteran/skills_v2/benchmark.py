"""Frozen V1 cases. Refit the same forward residual learner and compare paired losses."""

import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from veteran.skills.benchmark import KEY, TEAM, NAMES
from .learner import fit
from veteran.validation.score import Scores, holm
from veteran.validation.snapshot import require
from .build import OUT, BASE, HERE, V1


def enrich(g, profiles, style):
    g = g.merge(
        profiles[KEY + NAMES + ["latest", "spacing_beta", "speed_beta"]],
        how="left",
        on=KEY,
        validate="m:1",
    )
    g = g.merge(
        style, on=["arm", "season", "snapshot", "team_id"], how="left", validate="m:1"
    )
    require(not (g.latest >= g.snapshot).any(), "late profile")
    g["neutral"] = g.portability
    g["portability"] = (
        g.neutral + g.spacing_beta * g.space + g.speed_beta * g.speed
    ).where(g.exposure >= 200)
    g["neutral"] = g.neutral.where(g.portability.notna())
    return g


def rotation(p, s):
    r = enrich(
        pd.read_parquet(BASE / "veteran/nbafeeds/baseline/rotation.parquet"), p, s
    )
    r["move_date"] = pd.to_datetime(r.move_date, utc=True)
    w = (r.after - r.before) / 48
    by = [r[k] for k in TEAM]
    amt = w.abs().groupby(by).sum()
    out = {}
    for m in NAMES + ["neutral"]:
        volume = w.abs().where(r[m].notna(), 0).groupby(by).sum()
        out[m] = (
            (w * r[m]).groupby(by).sum().where((amt > 1e-8) & (volume >= amt * 0.5))
        )
    return (
        pd.DataFrame(out)
        .join(
            r.groupby(TEAM).agg(
                latest=("latest", "max"), team_stamp=("snapshot", "max")
            )
        )
        .reset_index()
    )


def run(out):
    plan = json.loads((HERE / "plan.json").read_text())
    p = pd.read_parquet(OUT / "profiles.parquet")
    s = pd.read_parquet(OUT / "styles.parquet")
    team = rotation(p, s)
    a = Scores(out, plan)
    versions = {m: [m] for m in NAMES}
    versions.update(joint=NAMES, permuted=NAMES)
    versions.update({"without_" + m: [v for v in NAMES if v != m] for m in NAMES})
    old = pd.read_csv(V1 / "comparisons.csv")
    support = []
    for (target, panel), records in old.groupby(["target", "panel"]):
        row = records.iloc[0]
        ref = row.reference
        weight = None if row.weight == "case" else row.weight
        source = pd.read_parquet(V1 / f"cases/{target}__{panel}.parquet")
        g = source.drop(
            columns=[
                c for c in source if c.endswith(("_used", "_through")) or c == "latest"
            ]
        ).rename(columns={m: "v1_" + m for m in versions})
        task = target.removeprefix("prior_")
        if task in ("net_rating", "original_trade"):
            keys = TEAM
            g = g.merge(team, on=TEAM, how="left", validate="1:1")
            require(g.team_stamp.eq(g.snapshot).all(), "rotation date")
        else:
            keys = ["season", "rid"] if "rid" in g else TEAM + ["player_id"]
            g = enrich(g, p, s)
        g = g.reset_index(drop=True)
        require(
            len(g) == row.n
            and g.snapshot.le(g.cutoff).all()
            and not (g.latest >= g.snapshot).any(),
            "forecast alignment",
        )
        pd.testing.assert_frame_equal(
            g[keys + ["actual", ref]],
            source[keys + ["actual", ref]].reset_index(drop=True),
        )
        a.clock(g, target + "." + panel)
        for m, cols in {**versions, "neutral": ["neutral"]}.items():
            pred, used, end = fit(g, cols, ref, plan, weight, m == "permuted")
            if row.loss == "binomial":
                pred[used] = pred[used].clip(0.001, 0.999)
            if target in ["actual_min", "actual_stocks", "actual_pra", "role_volume"]:
                pred[used] = np.maximum(pred[used], 0)
            require(
                not used[g.season == 2018].any()
                and (pred[~used] == g.loc[~used, ref]).all(),
                "fallback",
            )
            g["v2_" + m] = pred
            g["v2_" + m + "_used"] = used
            g["v2_" + m + "_through"] = end
            other = "portability" if m == "neutral" else m
            both = used & source[other + "_used"].to_numpy()
            support.append(
                [
                    target,
                    panel,
                    m,
                    len(g),
                    source[other + "_used"].sum(),
                    used.sum(),
                    both.sum(),
                    (pred != g[ref]).sum(),
                ]
            )
        candidates = ["v2_" + m for m in versions] + ["v2_neutral"]
        a.panel(g, target, panel, ref, candidates, keys, weight, row.loss, "incumbent")
        for m in versions:
            a.panel(
                g,
                target,
                panel,
                "v1_" + m,
                ["v2_" + m],
                keys,
                weight,
                row.loss,
                "v1",
                save=False,
            )
        a.panel(
            g,
            target,
            panel,
            "v2_neutral",
            ["v2_portability"],
            keys,
            weight,
            row.loss,
            "destination",
            save=False,
        )
        print(target, panel, flush=True)
    # Scores requires unique identifiers across reference families.
    for r in a.results:
        r["model"] = r["scope"] + "." + r["model"]
    # Calibration also contains repeated reference forecasts.
    a.calibration = pd.DataFrame(a.calibration).drop_duplicates().values.tolist()
    for name in ["folds"]:
        # Framework records rows in score order.
        rows = getattr(a, name)
        n = 9 if name == "folds" else 1
        require(len(rows) == len(a.results) * n, "unmatched folds")
        setattr(
            a,
            name,
            [[*r[:2], a.results[i // n]["model"], *r[3:]] for i, r in enumerate(rows)],
        )
    z = a.finish()
    z["metric"] = z.model.str.split("v2_").str[-1]
    require(len(z) == 67 * 26, "comparison count")
    v = z[z.scope == "v1"].merge(
        old.rename(columns={"model": "metric"}),
        on=["target", "panel", "metric"],
        validate="1:1",
    )
    require(len(v) == 804, "missing V1")
    np.testing.assert_allclose(v.base_x, v.score_y, rtol=1e-8, atol=1e-9)
    curr = z[z.scope == "incumbent"].merge(
        old.rename(columns={"model": "metric"}),
        on=["target", "panel", "metric"],
        validate="1:1",
    )
    np.testing.assert_allclose(curr.base_x, curr.base_y, rtol=1e-8, atol=1e-9)
    primary = z[
        (z.panel == "strict")
        & (z.metric.map(plan["primary"]) == z.target)
        & (z.scope != "destination")
    ].copy()
    require(len(primary) == 10, "primary tests")
    primary["holm_ten"] = holm(primary.p_flip)
    primary.to_csv(out / "primary.csv", index=False)
    pd.DataFrame(
        support, columns="target panel metric n v1_used v2_used both changed".split()
    ).to_csv(out / "updates.csv", index=False)
    leaders = z[(z.scope == "incumbent") & z.metric.isin(NAMES + ["joint"])]
    leaders.loc[leaders.groupby(["target", "panel"]).score.idxmin()].rename(
        columns={"model": "best_challenger"}
    ).to_csv(out / "leaders.csv", index=False)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp) / "results"
        dest.mkdir()
        run(dest)
        dest.rename(OUT / "bench")
