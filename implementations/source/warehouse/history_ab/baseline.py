def reproduce(db, out):
    def export(name, query):
        db.execute(f"create table {name} as {query}")
        db.execute(f"COPY {name} TO '{out / name}.csv' (HEADER, FORMAT CSV)")
        print(
            name,
            db.execute(
                f"select count(*) from read_csv_auto('{out / name}.csv')"
            ).fetchone()[0],
        )

    db.execute("""
    create temp table roster as select clean_name(display_name) n,team_id,player_id,game_date,available_at
    from roster_evidence where competition<>'all_star' and player_id is not null;
    create table links as
    with names as (
     select distinct player_name,team_id,published_at,
     clean_name(case when contains(player_name,',') then split_part(player_name,',',2)||split_part(player_name,',',1) else player_name end) n
     from reports where player_name is not null
    ), candidates as (
     select a.player_name,a.team_id,a.published_at,count(distinct r.player_id) ids,
     max(r.player_id) proposed, max(r.available_at) evidence
     from names a left join roster r on r.n=a.n and a.team_id=r.team_id
     and r.available_at<a.published_at and r.available_at>=a.published_at-interval 120 day
     group by all
    )
    select *,case when ids=1 then proposed end candidate from candidates;
    """)
    export(
        "injuries",
        """select season,player_name,team_id,game_date,game_id,candidate,ids,
    min(published_at) first_report,max(published_at) last_report,count(*) observations,
    max(evidence) latest_evidence_in_group
    from reports left join links using(player_name,team_id,published_at)
    where player_name is not null and player_id is null group by all order by observations desc""",
    )
    export(
        "injury_check",
        """select season,player_id is null missing,count(*) reports,
    count(candidate) matched,countif(candidate<>player_id) conflicts,
    countif(evidence>=published_at) bad_time
    from reports left join links using(player_name,team_id,published_at)
    where player_name is not null group by all order by 1,2""",
    )
    export(
        "missing_games",
        """with schedule as (select game_date,unnest([home_team_id,away_team_id]) team_id,game_id from games)
    select a.game_date,a.team_id,a.player_name is null placeholder,count(*) observations,
    case when max(b.n)=1 then max(b.gid) end retrospective_game
    from reports a left join (select game_date,team_id,count(distinct game_id) n,max(game_id) gid from schedule group by all) b using(game_date,team_id)
    where a.game_id is null group by all order by 1,2""",
    )
    export(
        "moves",
        """with candidates as (
    select t.trade_id,t.move_date,t.player,t.origin,t.destination,
    count(distinct r.player_id) ids,max(r.player_id) proposed,max(r.game_date) last_game,
    max(r.available_at) evidence
    from movement_review t left join roster r on clean_name(t.player)=r.n and r.game_date<t.move_date
    and r.game_date>=t.move_date-365 and r.available_at<t.available_at group by all
    ), last_teams as (
    select c.*,count(distinct r.team_id) teams,max(r.team_id) last_team
    from candidates c join movement_review t using(trade_id,move_date,player,origin,destination)
    left join roster r on r.player_id=c.proposed and r.game_date=c.last_game and r.available_at<t.available_at
    group by all
    )
    select t.* exclude(same_day_count),l.ids,l.last_game,l.last_team,l.evidence,
    case when ids=0 then 'no prior exact name'
    when ids<>1 or teams<>1 then 'ambiguous'
    when l.last_team<>t.from_team_id then 'origin disagreement'
    when (select count(*) from trade_legs z where z.move_date=t.move_date and
     (z.candidate_id=l.proposed or clean_name(z.player)=clean_name(t.player)))<>1
     or exists(select 1 from movements z where z.move_date=t.move_date and z.player_id=l.proposed) then 'same day review'
    when t.candidate_id is distinct from l.proposed then 'candidate unconfirmed'
    else 'extended window agreement' end audit_reason,
    case when ids=1 then proposed end prior_id
    from movement_review t join last_teams l using(trade_id,move_date,player,origin,destination)
    order by move_date,trade_id,player""",
    )
    export(
        "salary_queue",
        """select a.season,a.team_id,a.bbref_id,a.salary,
    case when count(distinct b.player_id)=1 then max(b.player_id) end retrospective_id,
    min(b.season) first_mapped_season,
    case when count(distinct b.player_id) filter(where b.season<a.season)=1 then max(b.player_id) filter(where b.season<a.season) end prior_season_id
    from salaries a left join salaries b on a.bbref_id=b.bbref_id and b.player_id is not null
    where a.player_id is null group by all order by 1,2,3""",
    )
    export(
        "salary_gaps",
        """select season,count(*) entries,countif(salary is null) missing_amount,
    countif(player_id is null) missing_identity,countif(player_id is null and salary is null) both_missing
    from salaries group by all order by 1""",
    )
    export(
        "early_absences",
        """select season,game_id,game_date,available_at,team_id,player_id,reason,comment
    from roster_evidence where season<=2018 and competition='regular_season' and reason='injury'
    order by available_at,game_id,team_id,player_id""",
    )
    export(
        "salary_check",
        """with prior as (
    select a.season,a.team_id,a.bbref_id,a.player_id,
    case when count(distinct b.player_id)=1 then max(b.player_id) end proposed
    from salaries a left join salaries b on a.bbref_id=b.bbref_id and b.season<a.season
    where a.player_id is not null group by all
    ) select season,count(*) known,count(proposed) matched,countif(proposed<>player_id) conflicts
    from prior group by all order by 1""",
    )
    export(
        "trade_keys",
        """select trade_id,move_date,player,origin,destination,count(*) legs
    from trade_legs where trade_id in (select trade_id from trade_legs group by 1 having count(distinct move_date)>1)
    group by all order by 1,2,3""",
    )
    for name, n in [("moves", 963), ("salary_queue", 306), ("early_absences", 3372)]:
        assert (
            db.execute(
                "select count(*) from read_csv_auto(?)", [str(out / (name + ".csv"))]
            ).fetchone()[0]
            == n
        )
    for name, query, n in [
        ("injuries", "sum(observations)", 15918),
        ("missing_games", "sum(observations)", 8529),
        ("moves", "countif(evidence>=available_at or last_game>=move_date)", 0),
        ("injury_check", "sum(bad_time)", 0),
    ]:
        assert (
            db.execute(
                f"select {query} from read_csv_auto(?)", [str(out / (name + ".csv"))]
            ).fetchone()[0]
            == n
        )
