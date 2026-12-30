import json
import numpy as np
import pandas as pd
from veteran.skills.benchmark import KEY, TEAM, NAMES as OLD
from veteran.skills_v2.build import BASE, V1
from veteran.skills_v2.learner import fit
from veteran.validation.score import Scores, holm
from veteran.validation.run import check
from .events import HERE, OUT, V2, NAMES, require

BENCH = OUT / "bench"
EXTRA = ["pretrend", "neutral"]


def enrich(g, p, s):
    g = g.merge(p, on=KEY, how="left", validate="m:1").merge(
        s, on=["arm", "season", "snapshot", "team_id"], how="left", validate="m:1"
    )
    require(not (g.latest >= g.snapshot).any(), "event date")
    ok = g.mean_fit.notna() & (g.volume >= 200)
    g["interaction"] = (
        g.three * g.coef_three
        + g.inside * g.coef_inside
        + g.creator * g.coef_creator
        + g.cross_space * g.three * g.inside
    ).where(ok)
    g["neutral"] = g.mean_fit.where(ok)
    g["scheme"] = (
        g.neutral
        + g.interaction
        + g.tempo * g.coef_tempo
        + g.tempo * g.fast * g.cross_speed
        + sum(
            g[x] * g["coef_" + x]
            for x in ["fast", "perimeter", "paint", "self_created"]
        )
    )
    return g


def rotation(p, s):
    r = enrich(
        pd.read_parquet(BASE / "veteran/nbafeeds/baseline/rotation.parquet"), p, s
    )
    r["move_date"] = pd.to_datetime(r.move_date, utc=True)
    w = (r.after - r.before) / 48
    by = [r[k] for k in TEAM]
    amt = w.abs().groupby(by).sum()
    result = {}
    for m in NAMES + EXTRA:
        vol = w.abs().where(r[m].notna(), 0).groupby(by).sum()
        result[m] = (
            (w * r[m]).groupby(by).sum().where((amt > 1e-8) & (vol >= amt * 0.5))
        )
    return (
        pd.DataFrame(result)
        .join(
            r.groupby(TEAM).agg(
                latest=("latest", "max"), team_stamp=("snapshot", "max")
            )
        )
        .reset_index()
    )


def run(out):
    check(V2)
    check(V1)
    plan = json.loads((HERE / "plan.json").read_text())
    p = pd.read_parquet(OUT / "profiles.parquet").query("half==-1")
    s = pd.read_parquet(OUT / "styles.parquet")
    team = rotation(p, s)
    a = Scores(out, plan)
    variants = {k: [k] for k in NAMES + EXTRA}
    variants.update(joint=NAMES, permuted=NAMES)
    variants.update({"without_" + m: [k for k in NAMES if k != m] for m in NAMES})
    anchor = pd.read_csv(V2 / "comparisons.csv")
    repair = pd.read_csv(V2 / "joint_repair.csv")
    use = []
    expected = []
    selected = []
    for (target, panel), z in anchor.groupby(["target", "panel"]):
        file = target + "__" + panel + ".parquet"
        src = pd.read_parquet(V2 / "cases" / file)
        fixed = pd.read_parquet(V2.parent / "repaired" / file)
        for col in ["season", "team_id", "move_date", "actual", "cutoff"]:
            require(fixed[col].equals(src[col]), "corrected V1 alignment")
        row = z[z.scope == "incumbent"].iloc[0]
        ref = row.reference
        weight = None if row.weight == "case" else row.weight
        task = target.removeprefix("prior_")
        isteam = task in ("net_rating", "original_trade")
        keys = (
            TEAM
            if isteam
            else ["season", "rid"]
            if "rid" in src
            else TEAM + ["player_id"]
        )
        cols = list(
            dict.fromkeys(
                keys
                + [
                    "team_id",
                    "arm",
                    "move_date",
                    "snapshot",
                    "actual",
                    "cutoff",
                    "label_at",
                    "released",
                    ref,
                    "v2_joint",
                ]
                + [c for c in ["attempts", "player_id"] if c in src]
            )
        )
        g = src[cols].copy()
        g["corrected_v1"] = fixed.corrected
        orig = repair[(repair.target == target) & (repair.panel == panel)].iloc[0]
        baselines = {
            "incumbent": (ref, row.base),
            "V1": ("corrected_v1", orig.base),
            "V2": ("v2_joint", orig.score),
        }
        singles = z[(z.scope == "v1") & z.reference.isin(["v1_" + k for k in OLD])]
        for label, field, prefix in [
            ("single1", "base", "v1_"),
            ("single2", "score", "v2_"),
        ]:
            best = singles.loc[singles[field].idxmin()]
            c = prefix + best.reference[3:]
            g[c] = src[c]
            baselines[label] = (c, best[field])
            selected.append([target, panel, label, c, best[field]])
        if isteam:
            g = g.merge(team, on=TEAM, how="left", validate="1:1")
            require(g.team_stamp.eq(g.snapshot).all(), "team snapshot")
        else:
            g = enrich(g, p, s)
        g = g.reset_index(drop=True)
        require(
            len(g) == row.n
            and g.snapshot.le(g.cutoff).all()
            and not (g.latest >= g.snapshot).any(),
            "dates",
        )
        pd.testing.assert_frame_equal(g[cols], src[cols].reset_index(drop=True))
        a.clock(g, target + "." + panel)
        for m, features in variants.items():
            pred, used, end = fit(g, features, ref, plan, weight, m == "permuted")
            if row.loss == "binomial":
                pred[used] = pred[used].clip(0.001, 0.999)
            if task in ["actual_min", "actual_stocks", "actual_pra", "role_volume"]:
                pred[used] = np.maximum(pred[used], 0)
            require(
                not used[g.season == 2018].any()
                and (pred[~used] == g.loc[~used, ref]).all(),
                "fallback",
            )
            g["v3_" + m] = pred
            g[m + "_used"] = used
            g[m + "_through"] = end
            use.append(
                [
                    target,
                    panel,
                    m,
                    len(g),
                    used.sum(),
                    (pred != g[ref]).sum(),
                    (used & fixed.corrected_used & src.v2_joint_used).sum(),
                ]
            )
        baselines.update(style=("v3_neutral", None), placebo=("v3_pretrend", None))
        for scope, (base, score) in baselines.items():
            models = {
                "incumbent": list(variants),
                "style": ["scheme"],
                "placebo": ["substitution"],
            }.get(scope, NAMES + ["joint"])
            start = len(a.results)
            fold = len(a.folds)
            a.panel(
                g,
                target,
                panel,
                base,
                ["v3_" + m for m in models],
                keys,
                weight,
                row.loss,
                scope,
                save=scope == "incumbent",
            )
            for result in a.results[start:]:
                if score is not None:
                    require(
                        np.isclose(result["base"], score, rtol=1e-8, atol=1e-9),
                        "baseline " + target + " " + scope,
                    )
                result["model"] = scope + "." + result["model"]
            for i in range(fold, len(a.folds)):
                f = list(a.folds[i])
                f[2] = scope + "." + f[2]
                a.folds[i] = f
            expected.append([target, panel, scope, len(models), len(a.results) - start])
        print(target, panel, flush=True)
    a.calibration = pd.DataFrame(a.calibration).drop_duplicates().values.tolist()
    z = a.finish()
    z["metric"] = z.model.str.split("v3_").str[-1]
    groups = pd.DataFrame(expected, columns="target panel scope planned scored".split())
    groups.to_csv(out / "grid.csv", index=False)
    require(len(z) + len(a.aliases) == 67 * 40, "missing scores")
    primary = z[
        (z.panel.isin(["strict", "strict_subset"]))
        & (z.metric.map(plan["primary"]) == z.target)
        & (z.scope.isin(["incumbent", "V1", "V2"]))
    ].copy()
    require(len(primary) == 15, "primary size")
    primary["holm_15"] = holm(primary.p_flip)
    primary.to_csv(out / "primary.csv", index=False)
    pd.DataFrame(
        use, columns="target panel metric n used changed shared".split()
    ).to_csv(out / "updates.csv", index=False)
    pd.DataFrame(
        selected, columns="target panel group_name chosen score".split()
    ).to_csv(out / "singles.csv", index=False)
    leaders = z[(z.scope == "incumbent") & z.metric.isin(NAMES + ["joint"])]
    leaders.loc[leaders.groupby(["target", "panel"]).score.idxmin()].rename(
        columns={"model": "best_challenger"}
    ).to_csv(out / "leaders.csv", index=False)


if __name__ == "__main__":
    BENCH.mkdir(exist_ok=False)
    run(BENCH)
