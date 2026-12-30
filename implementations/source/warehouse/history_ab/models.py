"""Offline sensitivity models. Labels are retrospective proxies, never external gold."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score


def conditional(g, p):
    odds = np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9))
    return odds / (
        1 + pd.Series(odds).groupby(np.asarray(g)).transform("sum").to_numpy()
    )


def model(db, out):
    d = db.sql("""select leg,pid,season,case when candidate_id is null then null else pid=candidate_id end y,
    candidate_id,package_id,exact_name::int exact,suffix::int suffix,sim,gap,
    (origin_ok and last_teams=1)::int team,ln(1+support) volume,
    month(move_date) between 6 and 9 summer from identity_candidates join trade_edges using(leg) order by leg,pid""").df()
    d["fresh"] = np.exp(-d.gap / 120)
    cols = ["exact", "suffix", "sim", "team", "volume", "fresh", "summer"]
    x = d[cols].to_numpy(float)
    y = d.y.fillna(False).to_numpy(int)
    known = d.y.notna().to_numpy()
    z = (x > np.array([0.5, 0.5, 0.91, 0.5, 2, 0.50, 0.5])).astype(int)
    preds = []
    states = []
    for yr in range(2018, 2027):
        # All appearances of any held player, including as a rival, excluded from fit.
        for k in range(5):
            te = (d.season == yr) & (
                d.candidate_id.fillna(d.groupby("leg").pid.transform("min")).astype(int)
                % 5
                == k
            )
            tr = (
                (d.season < yr)
                & known
                & (d.pid % 5 != k)
                & ((d.candidate_id.fillna(0) % 5) != k)
            )
            if not te.any():
                continue
            assert not (set(d.loc[tr, "package_id"]) & set(d.loc[te, "package_id"]))
            a = z[tr]
            b = y[tr]
            pos = (a[b == 1].sum(0) + 1) / (b.sum() + 2)
            neg = (a[b == 0].sum(0) + 1) / ((b == 0).sum() + 2)
            ll = z[te] @ np.log(pos / neg) + (1 - z[te]) @ np.log((1 - pos) / (1 - neg))
            scores = {"fs": expit(ll + np.log((b.sum() + 1) / ((b == 0).sum() + 1)))}
            for name, ix in [
                ("joint", list(range(7))),
                ("no_team", [0, 1, 2, 4, 5, 6]),
                ("no_time", [0, 1, 2, 3, 4]),
                ("name", [0, 1, 2]),
            ]:
                m = LogisticRegression(C=1, max_iter=400).fit(x[tr][:, ix], b)
                scores[name] = m.predict_proba(x[te][:, ix])[:, 1]
                states.append(
                    dict(
                        year=yr,
                        fold=k,
                        name=name,
                        coef=m.coef_.tolist(),
                        intercept=m.intercept_.tolist(),
                        rows=len(b),
                    )
                )
            tree = HistGradientBoostingClassifier(
                max_iter=30, max_leaf_nodes=5, random_state=3817
            ).fit(x[tr], b)
            scores["tree"] = tree.predict_proba(x[te])[:, 1]
            import pickle

            (out / f"tree-{yr}-{k}.pkl").write_bytes(pickle.dumps(tree))
            states.append(
                dict(
                    year=yr,
                    fold=k,
                    name="fs",
                    pos=pos.tolist(),
                    neg=neg.tolist(),
                    prior_odds=(b.sum() + 1) / ((b == 0).sum() + 1),
                )
            )
            for name, p in scores.items():
                h = d.loc[
                    te, ["season", "leg", "pid", "candidate_id", "package_id", "y"]
                ].copy()
                h["model"] = name
                h["fold"] = k
                h["p"] = conditional(h.leg, p)
                preds.append(h)
    (out / "states.json").write_text(json.dumps(states))
    f = pd.concat(preds, ignore_index=True)
    f.to_parquet(out / "linkage.parquet")
    assert f.groupby(["leg", "model"]).p.sum().max() <= 1 + 1e-10
    db.execute("create table identity_resolution as from f")
    v = f.dropna(subset=["y"]).copy()
    v["y"] = v.y.astype(int)
    v["bin"] = np.minimum(9, (v.p * 10).astype(int))
    v.groupby(["model", "bin"]).agg(
        n=("y", "size"), freq=("y", "mean"), prob=("p", "mean")
    ).to_csv(out / "calibration.csv")
    rows = []
    gates = []
    for name, g in v.groupby("model"):
        p = g.p.clip(1e-8, 1 - 1e-8)
        y = g.y
        fit = LogisticRegression(C=1e4).fit(np.log(p / (1 - p)).to_numpy()[:, None], y)
        rows.append(
            [
                name,
                len(y),
                ((p - y) ** 2).mean(),
                -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(),
                average_precision_score(y, p),
                fit.intercept_[0],
                fit.coef_[0, 0],
            ]
        )
        top = g.sort_values("p", ascending=False).drop_duplicates("leg")
        total = db.sql(
            "select count(candidate_id) from trade_edges where season>=2018"
        ).fetchall()[0][0]
        for threshold in [0.95, 0.975, 0.99, 0.995, 0.999]:
            s = top[top.p >= threshold]
            n = len(s)
            tp = int(s.y.sum())
            fp = n - tp
            gates.append(
                [
                    name,
                    threshold,
                    total,
                    len(top),
                    n,
                    tp,
                    fp,
                    tp / max(n, 1) if n else None,
                    tp / total,
                    2 * tp / (n + total),
                    1 - n / total,
                    s.p.sum() / total,
                    100 * fp + 0.2 * (total - n),
                ]
            )
    pd.DataFrame(
        rows, columns="model n brier logloss ap intercept slope".split()
    ).to_csv(out / "models.csv", index=False)
    pd.DataFrame(
        gates,
        columns="model threshold total generated accepted tp fp precision recall f1 abstain pac cost".split(),
    ).to_csv(out / "thresholds.csv", index=False)


def reporting(db, out):
    from sklearn.preprocessing import OneHotEncoder

    r = db.sql("select * from reporting order by season,game_id,team").df()
    # Descriptive penalized crossed effects. Early structural zeros and unknown starts excluded.
    r.groupby("season").agg(
        n=("team", "size"), reports=("reported", "sum"), clock=("start_time", "count")
    ).to_csv(out / "reporting.csv")
    s = r[(r.season >= 2019) & r.start_time.notna()].copy()
    enc = OneHotEncoder(handle_unknown="ignore")
    x = enc.fit_transform(s[["season", "team"]])
    m = LogisticRegression(C=1, max_iter=500).fit(x, s.reported)
    s["p"] = m.predict_proba(x)[:, 1]
    pd.DataFrame(
        {
            "feature": enc.get_feature_names_out(),
            "coef": m.coef_[0],
            "intercept": m.intercept_[0],
        }
    ).to_csv(out / "report_model.csv", index=False)
    rows = []
    for cap in [2, 5, 10, np.inf]:
        w = np.minimum(cap, 1 / s.p[s.reported])
        rows.append(
            [
                cap,
                len(w),
                s.p.min(),
                s.p.max(),
                w.max(),
                w.sum() ** 2 / (w @ w),
                w.sum() / len(s),
            ]
        )
    pd.DataFrame(
        rows, columns="clip n pmin pmax maxw kish weighted_fraction".split()
    ).to_csv(out / "ipw.csv", index=False)


def stats(db, out):
    queries = {
        "annual": """select season,count(*) legs,count(incumbent) baseline,countif(audit_reason='extended window agreement') extra,
    countif(official>0) external_n,countif(text_sources>0) documents,countif(official+text_sources>0) any_doc,
    countif(incumbent is null and official>0) reviewed_doc
    from transaction_assets left join moves using(trade_id,move_date,player,origin,destination) group by 1 order by 1""",
        "window": """select w,count(proposed) linked,countif(proposed=candidate_id) proxy_agree,
    countif(proposed<>candidate_id) proxy_conflict,countif(proposed is not null and official>0) official,
    countif(proposed is not null and text_sources>0) texts from windows join transaction_assets using(leg) group by 1 order by 1""",
        "reused": """select p.*,string_agg(distinct origin||'>'||destination,',') routes from transaction_packages p join trade_edges t using(package_id,trade_id,move_date) where reused group by all order by trade_id,move_date""",
        "salary_detail": """select season,count(*) n,count(prior_season_id) earlier,count(retrospective_id) hindsight from salary_queue group by 1 order by 1""",
        "injury_labels": """select season,label,count(*) n,countif(player_id is null) missing,countif(player_id is null and candidate is not null) recovered from injury_observations group by all order by 1,2""",
        "tiers": """select audit_reason,count(*) n,countif(official>0) official,countif(text_sources>0) texts,countif(official+text_sources>0) either from adjudication_cases where audit_reason is not null group by 1 order by 1""",
        "sample": """select season,initial_tier,official>0 tracked, count(*) n,countif(blind_rank<=3) sampled from adjudication_cases join trade_edges using(leg,move_date,player,origin,destination,trade_id) group by all order by 1,2,3""",
        "review": """select leg,trade_id,move_date,player,origin,destination from adjudication_cases where blind_rank<=3 order by leg""",
        "package_review": """select * from transaction_packages where broken>0 or reused order by package_id""",
        "alias_review": """select a.leg,a.player,c.pid,c.gap,c.sim,c.origin_ok,c.last_teams from trade_edges a join identity_candidates c using(leg) where incumbent is null and not exact_name and sim>=.88 order by leg,pid""",
        "document_cost": """select provider,count(distinct d.leg) evidence,count(distinct case when text_sources=1 and official=0 then d.leg end) only_source from documentary d join transaction_assets using(leg) group by 1""",
        "official_sources": """select s.url,count(*) extracted,count(e.leg) matched from source_evidence s left join external_matches e using(source_id) group by 1""",
        "injury_units": """select player_id is null missing,count(*) n,count(candidate) matched,countif(candidate<>player_id) conflicts,count(distinct (team_id,game_date,player_name)) units,count(distinct player_name) names from injury_observations where player_name is not null group by 1""",
        "totals": """select (select count(*) from canonical_players) players,(select count(*) from player_aliases) aliases,(select count(*) from named_notices) notices,(select count(*) from transaction_packages) packages,(select count(distinct package_id) from historical_truth) grouped,(select count(*) from correction_ledger) rulings,(select count(*) from draft_rights_intervals) rights,(select count(*) from injury_episodes) episodes,(select count(*) from rights) leads,(select count(*) from identity_candidates) pairs""",
        "variants": """select arm,reason,(select count(analysis_id) from scenario_at(timestamptz '2026-07-15',arm)) legs from (values ('D0','frozen',794),('D1','no independently qualified ID change',794),('D2','retain original movements',794),('D3','salary publication unknown',794),('D4','injury candidates shadow only',794),('D5','retrospective documentary overlay',794),('D6','raw 365-day stress only',1156)) t(arm,reason,expected)""",
    }
    for name, q in queries.items():
        db.sql(q).df().to_csv(out / (name + ".csv"), index=False)


if __name__ == "__main__":
    import duckdb, sys
    from pathlib import Path

    out = Path(sys.argv[1])
    db = duckdb.connect(str(out / "history.duckdb"))
    stats(db, out)
    reporting(db, out)
    model(db, out)
