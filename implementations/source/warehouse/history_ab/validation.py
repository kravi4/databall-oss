"""Measurement diagnostics. Scenario draws never change the original event stream."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def assign(scores):
    n = len(scores)
    # A distinct abstention slot for each leg. One capacity per source observation.
    _, ix = linear_sum_assignment(np.c_[scores, np.zeros((n, n))], maximize=True)
    return np.where(ix >= scores.shape[1], -1, ix)


def validate(db, out):
    rng = np.random.default_rng(3817)
    totals = []
    for label, src in [
        (
            "salary",
            """select season,bbref_id person,player_id truth,
      case when count(distinct player_id) over(partition by bbref_id order by season range between unbounded preceding and 1 preceding)=1
      then min(player_id) over(partition by bbref_id order by season range between unbounded preceding and 1 preceding) end p
      from salary_evidence where player_id is not null""",
        ),
        (
            "injury",
            """select season,player_id person,player_id truth,candidate p from injury_observations where player_id is not null""",
        ),
        (
            "trade",
            """select season,candidate_id person,candidate_id truth,proposed p from windows join trade_edges using(leg)
        where w=365 and candidate_id is not null""",
        ),
    ]:
        counts = db.sql(f"""select person,count(*) n,count(p) accepted,countif(p<>truth) errors from ({src})
        group by 1""").df()
        n, a, e = counts.iloc[:, 1:].sum()
        k = (counts.accepted > 0).sum()
        weights = counts.accepted.to_numpy()
        draws = []
        for _ in range(100):
            m = rng.choice(len(counts), (100, len(counts)))
            draws.extend(weights[m].sum(1) / counts.n.to_numpy()[m].sum(1))
        low, high = np.quantile(draws, [0.025, 0.975])
        totals.append(
            [
                label,
                n,
                a,
                e,
                k,
                a / n,
                low,
                high,
                1 - 0.05 ** (1 / k) if e == 0 else None,
                weights.sum() ** 2 / (weights @ weights),
            ]
        )
    pd.DataFrame(
        totals,
        columns="task n linked disagreement clusters coverage low high zero_bound kish".split(),
    ).to_csv(out / "proxy.csv", index=False)
    # Retrospective continuity at the next roster sighting, not survival of legal employment.
    data = db.sql("""with r as (select player_id,team_id,game_date,available_at,
       year(game_date)+if(month(game_date)>=7,1,0) yr from h.main.roster_evidence
       where competition!='all_star' and player_id is not null
       qualify count(*) over(partition by player_id,game_date)=1),
    a as (select *,game_date-lag(game_date) over w gap,lag(team_id) over w prior_team,
       lag(available_at) over w seen from r window w as (partition by player_id order by game_date))
    select yr,available_at,gap,team_id=prior_team y from a where gap between 1 and 730 and seen<available_at""").df()
    rows = []
    for year in range(2018, 2027):
        test = data[data.yr == year]
        train = data[(data.yr < year) & (data.available_at < test.available_at.min())]
        # Piecewise hazard estimator by length class, clipped for rare transitions.
        for l, u in [(1, 30), (31, 90), (91, 180), (181, 730)]:
            a = train[train.gap.between(l, u)]
            b = test[test.gap.between(l, u)]
            hazard = (len(a) - a.y.sum() + 0.5) / (a.gap.sum() + 1)
            score = np.exp(-hazard * b.gap)
            rows.append(
                [
                    year,
                    l,
                    u,
                    len(a),
                    len(b),
                    hazard,
                    b.y.mean(),
                    score.mean(),
                    np.mean((score - b.y) ** 2),
                ]
            )
    pd.DataFrame(
        rows,
        columns="season lower upper train n hazard observed estimate brier".split(),
    ).to_csv(out / "persistence.csv", index=False)
    # Individual and source deletion tests at the record level.
    checks = []
    for name, sql in {
        "no_future_links": "select count(*) from injury_observations where evidence>=published_at",
        "no_future_trade": "select count(*) from identity_candidates join trade_edges using(leg) where ev>=available_at or gap<=0",
        "one_destination": "select count(*) from historical_truth where from_team_id=to_team_id or to_team_id is null or from_team_id is null",
        "asset_key": "select count(*)-count(distinct leg) from historical_truth",
        "informed_prior": "select count(*) from reports_at(timestamptz '2015-01-01',true) where published_at>=timestamptz '2015-01-01'",
        "no_future_bridge": "select count(*) from salary_queue where prior_season_id is not null and first_mapped_season>=season",
        "unchanged_strict": "select abs(12720-countif(model_tier='strict')) from h.main.model_games_asof(timestamptz '2026-07-15')",
        "reviewed_all": "select abs(963-count(*)) from adjudication_cases where audit_reason is not null",
        "no_history_rewrite": "select abs(794-count(incumbent)) from movements_at(timestamptz '2026-07-15')",
        "all_links": "select abs(1305642-count(*)) from injury_observations",
        "one_original_self_loop": "select abs(1-countif(from_team_id=to_team_id)) from trade_edges",
        "no_rights_employment": "select count(*) from draft_rights_intervals where available_at is not null",
        "incumbent_recovery": "select count(*) from windows join trade_edges using(leg) where w=60 and proposed is distinct from incumbent",
    }.items():
        if name == "unchanged_strict":
            import duckdb

            with duckdb.connect("var/databall.duckdb", read_only=True) as raw:
                errors = raw.execute(sql.replace("h.main.", "")).fetchall()[0][0]
        else:
            errors = db.execute(sql).fetchall()[0][0]
        checks.append([name, errors])
        assert errors == 0, (name, errors)
    pd.DataFrame(checks, columns=["test", "failures"]).to_csv(
        out / "integrity.csv", index=False
    )
    # Within reused identifiers compare each leg to competing packages using dates and routes.
    d = db.sql(
        "select * from trade_edges where trade_id in(select trade_id from transaction_packages where reused) order by leg"
    ).df()
    rows = []
    for tid, g in d.groupby("trade_id"):
        dates = g.move_date.unique()
        routes = [
            set(g.loc[g.move_date == day, "origin"])
            | set(g.loc[g.move_date == day, "destination"])
            for day in dates
        ]
        shared = routes[0] == routes[1]
        days = (g.move_date.max() - g.move_date.min()).days
        rows.append(
            [
                tid,
                len(g),
                days,
                shared,
                "cross-date review" if shared and days <= 3 else "keep separated",
            ]
        )
    pd.DataFrame(rows, columns="trade_id legs days same_teams proposal".split()).to_csv(
        out / "collisions.csv", index=False
    )
    # Select one archival observation per leg and vice versa within season.
    src = db.sql("select * from source_evidence order by source_id").df()
    edges = db.sql(
        "select leg,season,move_date,destination,player,norm(player) n from trade_edges order by leg"
    ).df()
    import re, unicodedata

    def clean(n):
        return re.sub("[^a-z0-9]", "", unicodedata.normalize("NFKD", n).lower())

    links = []
    for y, g in edges.groupby("season"):
        h = src[src.season == y]
        if h.empty:
            continue
        a = np.array(
            [
                [
                    1
                    if clean(r.reported) == l.n
                    and r.destination == l.destination
                    and (
                        not r.locator.startswith("20")
                        or r.locator == str(l.move_date.date())
                    )
                    else -1
                    for r in h.itertuples()
                ]
                for l in g.itertuples()
            ]
        )
        for leg, i in zip(g.leg, assign(a)):
            if i >= 0:
                links.append([leg, h.iloc[i].source_id])
    pd.DataFrame(links, columns=["leg", "source_id"]).to_csv(
        out / "assignment.csv", index=False
    )
    # Clustered stress scenarios, shared identity uncertainty for all repeated observations.
    samples = []
    g = db.sql("""select t.package_id,m.prior_id from moves m join trade_edges t using(trade_id,move_date,origin,destination,player)
      where audit_reason='extended window agreement'""").df()
    for unit in ["package_id", "prior_id"]:
        sizes = g.groupby(unit).size().to_numpy()
        for p in [0.8, 0.95, 0.99]:
            a = 794 + (rng.random((10000, len(sizes))) < p) @ sizes
            samples.append(
                [unit, p, len(sizes), a.mean(), *np.quantile(a, [0.025, 0.975])]
            )
    pd.DataFrame(
        samples, columns="cluster assumed_validity groups expected low high".split()
    ).to_csv(out / "scenario.csv", index=False)
    # Controlled imputation of added signals using a shared per-player Bernoulli shock.
    # Fixed fitted coefficients, so conditional rather than full retraining uncertainty.
    outrows = []
    for task in ["actual_pra", "actual_min"]:
        g = pd.read_parquet(out / f"{task}__strict.parquet")
        people, idx = np.unique(g.player_id, return_inverse=True)
        for p in [0.8, 0.95, 0.99]:
            shared = rng.random((500, len(people))) < p
            y = g.actual.to_numpy()
            yhat = np.where(shared[:, idx], g.joint.to_numpy(), g.base.to_numpy())
            delta = np.sqrt(np.mean((yhat - y) ** 2, axis=1)) - np.sqrt(
                np.mean((g.base - y) ** 2)
            )
            outrows.append(
                [
                    task,
                    p,
                    delta.mean(),
                    delta.std(),
                    *np.quantile(delta, [0.025, 0.975]),
                ]
            )
    pd.DataFrame(
        outrows, columns="task assumed_validity delta sd low high".split()
    ).to_csv(out / "forecast_stress.csv", index=False)


def controls(db, out):
    # Inject corruptions into all eligible roster checks, retaining ambiguous states.
    rows = []
    for test, name, team, delay in [
        ("normal", "norm(t.player)", "t.from_team_id", 0),
        (
            "reverse",
            "norm(split_part(t.player,' ',2)||split_part(t.player,' ',1))",
            "t.from_team_id",
            0,
        ),
        ("typo", "norm(t.player)||'x'", "t.from_team_id", 0),
        ("wrong_team", "norm(t.player)", "t.to_team_id", 0),
        ("delayed", "norm(t.player)", "t.from_team_id", 90),
        ("deleted", "norm(t.player)", "t.from_team_id", 800),
    ]:
        sql = f"""with p as (select leg,candidate_id,r.pid, r.team_id={team} ok,
        dense_rank() over(partition by leg order by r.game_date desc) rk from trade_edges t join
        (select player_id pid,team_id,game_date,available_at,norm(display_name) n from h.main.roster_evidence where competition!='all_star') r
        on {name}=r.n and r.game_date between t.move_date-365 and t.move_date-1
        and r.available_at+interval {delay} day<t.available_at),
        q as (select leg,max(candidate_id) truth,max(pid) proposed from p group by leg having count(distinct pid)=1 and countif(rk=1)=1 and bool_or(ok) filter(rk=1))
        select count(*),countif(truth<>proposed),countif(truth is null) from q"""
        rows.append([test, *db.sql(sql).fetchall()[0]])
    pd.DataFrame(rows, columns="test linked disagreement unlabelled".split()).to_csv(
        out / "negative.csv", index=False
    )
    for name, query in {
        "external": "from validation_results order by 1",
        "roster_holdout": "select domain,count(*) n,countif(n=1 and proposed=external_id) agree,countif(n=1 and proposed<>external_id) disagree from roster_check group by domain",
        "salary_external": "from salary_review order by season,bbref_id",
        "unseen_leads": """select m.trade_id,m.move_date,m.player,m.origin,m.destination,m.audit_reason,b.external_id from moves m join bridge b on b.n=norm(m.player) where audit_reason<>'extended window agreement'""",
        "blind_checks": """select domain,count(distinct external_id) ids,countif(proposed=external_id) supported from heldout where proposed is not null group by domain""",
        "bridge_summary": """select count(*) n,countif(pid is not null and retrospective_id is null) unique_extra,
       countif(coalesce(pid,retrospective_id) is null) still_open,countif(pid<>retrospective_id) conflict from salary_review""",
        "ledger": "from correction_ledger order by leg",
        "injury_leads": """select r.player_name,team_id,season,b.external_id,count(*) observations from injury_observations r join bridge b on
     b.n=norm(case when contains(player_name,',') then split_part(player_name,',',2)||split_part(player_name,',',1) else player_name end)
     where player_id is null and candidate is null group by all order by season,player_name""",
    }.items():
        db.sql(query).df().to_csv(out / (name + ".csv"), index=False)
    assert db.sql("select count(*) from unresolved_packages").fetchall() == [(0,)]
    assert db.sql("select count(*) from salary_review").fetchall() == [(306,)]
    # Independent gold absent. Do not test precision against inherited proxy matches.
    pd.DataFrame(
        {
            "domain": ["trade", "injury", "salary"],
            "holm_family_size": [3] * 3,
            "status": ["unidentified without independent labels"] * 3,
        }
    ).to_csv(out / "multiplicity.csv", index=False)
