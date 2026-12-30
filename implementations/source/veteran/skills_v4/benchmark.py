"""Every V4 forecast compared on paired cases to the frozen incumbent and earlier versions."""

import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from veteran.validation.run import check
from veteran.validation.score import Scores, holm
from veteran.skills_v3.events import NAMES as THIRD
from .state import V3, HERE, OUT, require
from .forecast import TEAM, KEY, SIGNALS, VARIANTS, forecast, rotation

B = OUT / "bench"
MODELS = list(VARIANTS) + ["nested"]
BASES = ["incumbent", "V1", "V2", "V3", "single1", "single2", "single3"]


def score(a, g, target, panel, refs, keys, loss, weight, models=MODELS, save=True):
    for scope, (ref, base) in refs.items():
        start = len(a.results)
        fold = len(a.folds)
        a.panel(
            g,
            target,
            panel,
            ref,
            ["v4_" + m for m in models],
            keys,
            weight,
            loss,
            scope,
            save=save and scope == "incumbent",
        )
        for r in a.results[start:]:
            if base is not None:
                require(
                    np.isclose(base, r["base"], rtol=1e-8, atol=1e-9),
                    "anchor " + scope + target,
                )
            r["model"] = scope + "." + r["model"]
        for i in range(fold, len(a.folds)):
            row = list(a.folds[i])
            row[2] = scope + "." + row[2]
            a.folds[i] = row


def finish(a):
    a.calibration = pd.DataFrame(a.calibration).drop_duplicates().values.tolist()
    z = a.finish()
    z["variant"] = z.model.str.split(".").str[-1].str[3:]
    return z


def run(out):
    check(V3)
    plan = json.loads((HERE / "plan.json").read_text())
    a = Scores(out, plan)
    prev = pd.read_csv(V3 / "comparisons.csv")
    p = pd.read_parquet(OUT / "profiles.parquet")
    require(
        (p.latest < p.snapshot).all() and (p.lineup_latest < p.snapshot).all(), "clock"
    )
    p["latest"] = p[["latest", "lineup_latest"]].max(axis=1)
    p = p[KEY + SIGNALS + ["latest"]]
    team = rotation(p)
    support = []
    tournament = []
    refs_log = []
    for (target, panel), z in prev.groupby(["target", "panel"]):
        f = pd.read_parquet(V3 / f"cases/{target}__{panel}.parquet")
        r = z[z.scope == "incumbent"].iloc[0]
        weight = None if r.weight == "case" else r.weight
        refs = {}
        for k in BASES:
            if k in ("V3", "single3"):
                rows = z[z.scope == "incumbent"]
                if k == "V3":
                    chosen = rows[rows.model == "incumbent.v3_joint"].iloc[0]
                else:
                    rows = rows[rows.model.isin(["incumbent.v3_" + m for m in THIRD])]
                    chosen = rows.loc[rows.score.idxmin()]
                refs[k] = (chosen.model.split(".")[1], chosen.score)
            else:
                row = z[z.scope == k].iloc[0]
                refs[k] = (row.reference, row.base)
            refs_log.append([target, panel, k, *refs[k]])
        task = target.removeprefix("prior_")
        isteam = task in ["net_rating", "original_trade"]
        keys = (
            TEAM
            if isteam
            else ["season", "rid"]
            if "rid" in f
            else TEAM + ["player_id"]
        )
        keep = list(
            dict.fromkeys(
                keys
                + [
                    "team_id",
                    "move_date",
                    "arm",
                    "snapshot",
                    "actual",
                    "label_at",
                    "cutoff",
                    "released",
                ]
                + [k for k in ["attempts", "player_id"] if k in f]
                + [v[0] for v in refs.values()]
            )
        )
        g = f[keep].copy()
        if isteam:
            g = g.merge(team, on=TEAM, how="left", validate="1:1")
            require(g.snapshot.eq(g.team_stamp).all(), "team date")
        else:
            g = g.merge(p, on=KEY, how="left", validate="m:1")
        g = g.reset_index(drop=True)
        pd.testing.assert_frame_equal(g[keep], f[keep].reset_index(drop=True))
        require(
            g.snapshot.le(g.cutoff).all() and not g.latest.ge(g.snapshot).any(),
            "future data",
        )
        a.clock(g, target + "." + panel)
        g, selected, counts = forecast(g, r.reference, task, r.loss, weight, plan)
        tournament.extend([[target, panel, *v] for v in selected])
        support.extend([[target, panel, *v] for v in counts])
        score(a, g, target, panel, refs, keys, r.loss, weight)
        print(target, panel, flush=True)
    z = finish(a)
    require(len(z) + len(a.aliases) == 67 * len(MODELS) * len(BASES), "incomplete grid")
    primary = z[
        z.panel.isin(["strict", "strict_subset"])
        & (z.variant.map(plan["primary"]) == z.target)
        & z.scope.isin(BASES[:4])
    ].copy()
    require(len(primary) == 20, "missing primary")
    primary["holm_20"] = holm(primary.p_flip)
    primary["practical"] = primary.delta <= -plan["practical_fraction"] * primary.base
    primary.to_csv(out / "primary.csv", index=False)
    pd.DataFrame(support, columns="target panel variant n used changed".split()).to_csv(
        out / "updates.csv", index=False
    )
    pd.DataFrame(
        tournament,
        columns="target panel year choice inner_seasons training_cases last_label earliest_cutoff".split(),
    ).to_csv(out / "selector.csv", index=False)
    pd.DataFrame(refs_log, columns="target panel scope anchor score".split()).to_csv(
        out / "anchors.csv", index=False
    )
    d = z[(z.scope == "incumbent") & (z.variant != "permuted")]
    d.loc[d.groupby(["target", "panel"]).score.idxmin()].rename(
        columns={"model": "best_challenger"}
    ).to_csv(out / "leaders.csv", index=False)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp) / "results"
        path.mkdir()
        run(path)
        path.rename(B)
