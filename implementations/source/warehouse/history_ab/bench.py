"""Matched rescoring and rolling shadow refits. No prior release writes."""

from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.stats import t
from veteran.skills_v13.base import TEAM, cases, read


def metrics(g, p, control):
    y = g.actual.to_numpy(float)
    w = g.w.to_numpy(float)
    a = w * (y - g[control].to_numpy(float)) ** 2
    b = w * (y - g[p].to_numpy(float)) ** 2
    z = pd.DataFrame(dict(a=a, b=b, w=w, year=g.season.values)).groupby("year").sum()
    rm = lambda s: np.sqrt(s.sum() / w.sum())
    x = rm(a)
    y1 = rm(b)
    d = (np.sqrt(z.b / z.w) - np.sqrt(z.a / z.w)).values
    n = len(d)
    boot = np.random.default_rng(3817).multinomial(n, np.ones(n) / n, size=10000)
    delta = np.sqrt((boot @ z.b.values) / (boot @ z.w.values)) - np.sqrt(
        (boot @ z.a.values) / (boot @ z.w.values)
    )
    lo, hi = np.quantile(delta, [0.025, 0.975])
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    flip = np.mean(abs(signs @ d) >= abs(d.sum()) - 1e-10)
    mde = (
        (t.ppf(0.975, n - 1) + 0.8416) * np.std(d, ddof=1) / np.sqrt(n)
        if n > 1
        else np.nan
    )
    return [
        len(g),
        n,
        w.sum() ** 2 / (w @ w),
        x,
        y1,
        y1 - x,
        1 - y1 / x if x else np.nan,
        lo,
        hi,
        flip,
        mde,
    ]


def downstream(db, out):
    people = pd.read_csv(
        "veteran/results/projection_players.csv",
        usecols=TEAM + ["player_id", "mechanism", "kind", "released", "event_date"],
    )
    people.move_date = pd.to_datetime(people.move_date, utc=True, format="mixed")
    people = people[~people.released].drop_duplicates(TEAM + ["player_id"])
    scores = []
    yearly = []
    focus = []
    split = []
    cohort = []
    effects = []
    fits = []
    cols = "n blocks kish control rmse delta gain low high flip mde".split()

    def score(g, k, arm, cand, base, group="all"):
        ok = g[[cand, base, "actual", "w"]].notna().all(axis=1)
        s = g.loc[ok]
        if len(s) == 0:
            return
        row = [k, arm, group, cand, base, len(g) - len(s)] + metrics(s, cand, base)
        scores.append(row)
        if group == "all":
            for yr, a in s.groupby("season"):
                yearly.append(
                    [
                        k,
                        arm,
                        cand,
                        yr,
                        len(a),
                        np.sqrt(np.average((a.actual - a[cand]) ** 2, weights=a.w)),
                    ]
                )
        return row

    for arm in ["strict", "full"]:
        g = (
            read("margins")
            .query("arm==@arm and season>=2019")
            .rename(columns={"pts": "actual"})
            .copy()
        )
        g["w"] = 1.0
        focus.append(score(g, "margin", arm, "h1", "basic"))
        for k in ["unseen", "actual_pra", "actual_min", "surplus_m", "original_trade"]:
            panels = (
                [arm]
                if k != "original_trade" or arm != "strict"
                else ["strict_history", "strict_subset"]
            )
            for panel in panels:
                key = k + "__" + panel
                g = cases(key).merge(
                    read("selector_" + key), on="case_id", validate="1:1"
                )
                if k in ["actual_pra", "actual_min"]:
                    g = g.loc[~g.released].copy()
                g["w"] = g.weight if k == "unseen" else 1.0
                if k == "unseen":
                    focus.append(
                        score(g, k, panel, "v13_joint", "v13_def_role", "focused")
                    )
                for p in ["corrected_v1"] + [f"v{i}_joint" for i in range(2, 14)]:
                    if p in g:
                        row = score(g, k, panel, p, "champion")
                        if p == "v13_joint" and k == "actual_pra":
                            focus.append(row)
                if k in ["unseen", "original_trade"]:
                    continue
                g = g.merge(
                    people.drop(columns="released"),
                    on=TEAM + ["player_id"],
                    how="left",
                    validate="m:1",
                )
                g["mechanism"] = g.mechanism.fillna("unmapped")
                for mech, h in g.groupby("mechanism"):
                    score(h, k, panel, "v13_joint", "champion", mech)

                # Pre-cutoff signals. No candidate_id, later observations or adjudication labels.
                q = g[
                    ["case_id", "cutoff", "player_id", "team_id", "event_date"]
                ].copy()
                q["event_date"] = pd.to_datetime(q.event_date)
                a = db.sql("""with tr as (
                select q.case_id,count(distinct t.leg) filter(where t.incumbent=q.player_id) old_move,
                 count(distinct t.leg) filter(where t.incumbent is null and w.proposed=q.player_id) extra_move
                from q left join trade_edges t on t.to_team_id=q.team_id and t.move_date=q.event_date and t.available_at<q.cutoff
                left join windows w on t.leg=w.leg and w.w=365 group by q.case_id),
                inj as (select q.case_id,count(distinct game_date) filter(where i.player_id=q.player_id) old_inj,
                count(distinct game_date) filter(where i.player_id is null and candidate=q.player_id) extra_inj
                from q left join injury_observations i on q.player_id=coalesce(i.player_id,i.candidate)
                and i.published_at<q.cutoff and i.published_at>=q.cutoff-interval 365 day and i.label='medical'
                group by q.case_id) select * from tr join inj using(case_id)""").df()
                g = g.merge(a, on="case_id", validate="1:1")
                for f in ["old_move", "extra_move", "old_inj", "extra_inj"]:
                    g[f] = np.log1p(g[f].astype(float))
                g["past_mean"] = g.champion
                for variant, xx in [
                    ("base", ["old_move", "old_inj"]),
                    ("move", ["old_move", "old_inj", "extra_move"]),
                    ("inj", ["old_move", "old_inj", "extra_inj"]),
                    ("joint", ["old_move", "old_inj", "extra_move", "extra_inj"]),
                ]:
                    g[variant] = g.champion.astype(float)
                    for year, te in g.groupby("season"):
                        train = g[(g.season < year) & (g.label_at < te.cutoff.min())]
                        if len(train) < 50:
                            continue
                        assert train.label_at.max() < te.cutoff.min()
                        m = Ridge(alpha=25).fit(
                            train[xx], train.actual - train.champion
                        )
                        fits.append(
                            [
                                k,
                                panel,
                                year,
                                variant,
                                len(train),
                                str(train.label_at.max()),
                                str(te.cutoff.min()),
                                m.intercept_,
                                str(m.coef_.tolist()),
                            ]
                        )
                        g.loc[te.index, variant] = te.champion + m.predict(te[xx])
                        g.loc[te.index, "past_mean"] = train.actual.mean()
                    score(g, k, panel, variant, "champion", "refit")
                for p in ["past_mean", "move", "inj", "joint"]:
                    score(g, k, panel, p, "base")
                for mech, h in g.groupby("mechanism"):
                    score(h, k, panel, "joint", "base", mech)
                ranks = lambda col: g.groupby(TEAM)[col].rank(
                    method="average", ascending=False
                )
                effects.append(
                    [
                        k,
                        panel,
                        len(g),
                        int((g.extra_move > 0).sum()),
                        int((g.extra_inj > 0).sum()),
                        int((ranks("joint") != ranks("base")).sum()),
                        int((g.joint - g.base).abs().gt(1e-8).sum()),
                    ]
                )
                g[
                    [
                        "case_id",
                        "season",
                        "mechanism",
                        "team_id",
                        "player_id",
                        "cutoff",
                        "label_at",
                        "actual",
                        "champion",
                        "old_move",
                        "old_inj",
                        "extra_move",
                        "extra_inj",
                        "past_mean",
                        "base",
                        "move",
                        "inj",
                        "joint",
                    ]
                ].to_parquet(out / (key + ".parquet"))
    names = ["task", "panel", "group", "model", "reference", "unmatched"] + cols
    pd.DataFrame(scores, columns=names).to_csv(out / "benchmark.csv", index=False)
    pd.DataFrame(yearly, columns="task panel model season n rmse".split()).to_csv(
        out / "annual_scores.csv", index=False
    )
    pd.DataFrame(
        effects,
        columns="task panel n move injury rank_changed predictions_changed".split(),
    ).to_csv(out / "refits.csv", index=False)
    pd.DataFrame(
        fits,
        columns="task panel season model n train_end test_start intercept coefficients".split(),
    ).to_csv(out / "fits.csv", index=False)
    f = pd.DataFrame(focus, columns=names)
    spec = pd.read_csv("research/releases/v13/focus.csv")
    for arm in ["strict", "full"]:
        a = f[f.panel == arm]
        b = spec[spec.arm == arm]
        assert np.allclose(
            a[["n", "control", "rmse"]], b[["n", "base", "score"]], rtol=1e-6
        )
    f.to_csv(out / "focus.csv", index=False)


if __name__ == "__main__":
    import sys, duckdb

    out = Path(sys.argv[1])
    db = duckdb.connect(str(out / "history.duckdb"), read_only=True)
    downstream(db, out)
