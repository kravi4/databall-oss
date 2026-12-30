create table crosswalk as
select distinct lower(BBRefID) bbref_id,try_cast(NBAID as bigint) pid,BBRefName,NBAName,
try_strptime(BBRefBirthDate,'%m/%d/%Y')=try_strptime(NBABirthDate,'%m/%d/%Y') birth_agreement,
timestamptz '2020-01-30 21:33:49+00' available_at
from cw
where try_cast(NBAID as bigint)>0 and length(BBRefID)>4
qualify count(distinct pid) over(partition by lower(BBRefID))=1 and count(distinct BBRefID) over(partition by pid)=1;
create table bridge as
with a as (select pid,unnest([norm(BBRefName),norm(NBAName)]) n from crosswalk)
select n,min(pid) external_id from a where length(n)>5 group by n having count(distinct pid)=1;
create table heldout as
with j as (
select 'salary' as domain,prior_season_id proposed,pid external_id,retrospective_id legacy
from salary_queue left join crosswalk using(bbref_id)
union all
select 'trade',case when audit_reason='extended window agreement' then prior_id end,b.external_id,candidate_id
from moves m left join bridge b on b.n=norm(m.player)
union all
select 'injury',candidate,b.external_id,null
from injury_observations r left join bridge b on b.n=norm(case when contains(player_name,',') then split_part(player_name,',',2)||split_part(player_name,',',1) else player_name end)
where r.player_name is not null and player_id is null)
select * from j;
create table roster_check as
select * from (
select 'injury' as domain,a.candidate proposed,min(r.player_id) external_id,count(distinct r.player_id) n from (
 select distinct season,team_id,player_name,candidate from injury_observations where player_id is null and candidate is not null) a
left join h.main.season_rosters r on a.team_id=r.TeamID and a.season=r.end_year and norm(r.player)=
norm(case when contains(a.player_name,',') then split_part(a.player_name,',',2)||split_part(a.player_name,',',1) else a.player_name end)
group by a.season,a.team_id,a.player_name,a.candidate
union all
select 'trade',m.prior_id,min(r.player_id),count(distinct r.player_id) from moves m
join trade_edges t using(trade_id,origin,destination,move_date,player)
left join h.main.season_rosters r on t.to_team_id=r.TeamID and t.season=r.end_year and norm(r.player)=norm(t.player)
where audit_reason='extended window agreement' group by t.leg,m.prior_id);
create table validation_results as
select domain,count(*) n,count(proposed) proposals,count(external_id) external_n,
countif(proposed=external_id) agreements,countif(proposed<>external_id) conflicts,
countif(proposed is null and external_id is not null) new_leads,count(distinct external_id) people
from heldout group by 1;
create table data_quality_metrics as select season,count(*) n,count(incumbent) supported,
countif(official>0) destination_mentions,countif(text_sources>0) text_mentions from transaction_assets group by 1;
create table schedule_resolution as from missing_games;
create table salary_review as
select s.*,pid,birth_agreement,available_at crosswalk_time,case when prior_season_id<>pid then 'CONTRADICTED'
when pid=prior_season_id then 'SUPPORTED' when pid is not null then 'REVIEW_REQUIRED' else 'UNRESOLVED' end disposition
from salary_queue s left join crosswalk using(bbref_id);
create table variant_moves as
select t.leg,t.package_id,t.move_date,t.available_at,t.incumbent,
case when m.audit_reason='extended window agreement' then m.prior_id end retrospective_proposal,
w.proposed shadow from trade_edges t left join moves m using(trade_id,move_date,player,origin,destination)
join windows w on t.leg=w.leg and w.w=365;
create macro scenario_at(t,variant) as table
select leg,package_id,move_date,available_at,case when variant='D6' then shadow else incumbent end analysis_id
from variant_moves where available_at<t and variant in ('D0','D1','D2','D3','D4','D5','D6');
create table candidate_changes as
select 'trade' as domain,package_id||'|'||leg record_key,incumbent original_id,retrospective_proposal proposed_id,
 available_at effective_at,null::timestamptz publication, '365 days and legacy candidate' rule
from variant_moves where retrospective_proposal is not null
union all
select 'salary',concat_ws('|',season,team_id,bbref_id),null,coalesce(prior_season_id,pid,retrospective_id),
null,null,'earlier season, external, then later mapping' from salary_review
union all
select 'injury',sha256(concat_ws('|',published_at,team_id,player_name,game_id,game_date,reason,status)),
player_id,candidate,published_at,published_at,'120 day team match'
from injury_observations where player_id is null and player_name is not null;
create table state_events as
select player_id,team_id,known,action,transaction_id::varchar source_key,
case when action='Waived' then 'exit reported' when action='Traded' then 'direction unresolved'
when action='Contract Converted' then 'conversion reported' else 'entry reported' end interpretation
from named_notices
union all select player_id,team_id,valid_from,'appearance evidence',game_id,'roster observation' from employment_intervals;
create macro last_event_at(t) as table
select * from state_events where known<t qualify dense_rank() over(partition by player_id order by known desc)=1;
create table asset_flows as
select leg,package_id,player,asset,from_team_id team_id,-1 units from historical_truth
union all select leg,package_id,player,asset,to_team_id,1 from historical_truth;
create view unresolved_packages as select package_id,leg,sum(units) net from asset_flows
group by all having sum(units)<>0 or count(distinct team_id)<>2;
