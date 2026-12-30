-- All h.main objects are read only. Unknown publication dates stay out of the feature clock.
create table canonical_players as select * from h.main.player_ids;
create table player_aliases as select distinct player_id,display_name,norm(display_name) n,min(available_at) first_seen
 from h.main.roster_evidence where competition!='all_star' group by all;
create table source_evidence as select *, sha256(concat_ws('|',url,reported,destination,locator)) as source_id,
 date '2026-12-27' retrieved, 'fact extract v1, rights unverified' provenance from 'warehouse/history_ab/official.csv';
create table trade_edges as
select row_number() over(order by move_date,trade_id,origin,destination,player) leg,
concat_ws('|','linkage',trade_id,move_date) package_id,
left(source_season,4)::int+1 season,t.*,m.player_id incumbent,m.method,
case when trade_id='14-02' and player in ('gary harris','jusuf nurkic','doug mcdermott')
then 'documented draft rights' when trade_id='14-02' then 'player' else 'unclassified interest' end asset
from h.main.trade_legs t join h.main.movements m using(trade_id,move_date,player,origin,destination);
create table external_matches as
select leg,source_id,url,locator from trade_edges t join source_evidence s using(season,destination)
where norm(t.player)=norm(s.reported) and (not starts_with(locator,'20') or try_cast(locator as date)=move_date)
qualify count(*) over(partition by source_id)=1;
create table documentary as
with a as (
select leg,'ESPN' provider,source_time reported_at,sha256(description) ref,
 contains(norm(description),'rights') rights,
 contains(norm(description),'pick') picks,contains(norm(description),'cash') cash
from trade_edges t join h.main.transaction_observations e on e.source_time::date between t.move_date-2 and t.move_date+2
and e.team_id in (t.from_team_id,t.to_team_id) and contains(norm(e.description),norm(t.player))
union all
select leg,'BRef',e.available_at,sha256(description),contains(norm(description),'rights'),
contains(norm(description),'pick'),contains(norm(description),'cash')
from trade_edges t join h.main.transactions e on e.transaction_date between t.move_date-2 and t.move_date+2
and e.team_id in (t.from_team_id,t.to_team_id) and contains(norm(e.description),norm(t.player)))
select distinct * from a;
create table transaction_assets as
select t.*,coalesce(external_n,0) official, coalesce(doc_n,0) text_sources,rights,picks,cash
from trade_edges t left join (select leg,count(*) external_n from external_matches group by leg) using(leg)
left join (select leg,count(distinct provider) doc_n,bool_or(rights) rights,bool_or(picks) picks,bool_or(cash) cash from documentary group by leg) using(leg);
create table transaction_packages as
select package_id,trade_id,move_date,count(*) legs,countif(official>0) corroborated,
countif(from_team_id is null or to_team_id is null or from_team_id=to_team_id) broken,
bool_or(picks) pick_mentioned,bool_or(cash) cash_mentioned,
count(*) over(partition by trade_id)>1 reused
from transaction_assets group by package_id,trade_id,move_date;
create table rights as select leg,player,move_date,from_team_id,to_team_id,package_id,
case when asset='documented draft rights' then 'VERIFIED' else 'REVIEW_REQUIRED' end tier
from transaction_assets where asset='documented draft rights' or rights;
create table employment_intervals as select * from h.main.roster_intervals;
create table notices as
select transaction_id,transaction_date,available_at,team_id,transaction_type,description
from h.main.transactions where transaction_type in ('Signed','Waived','Contract Converted','Claimed','Claimed off Waivers','Traded');
create table named_notices as
with tokens as materialized (select *,norm(description) txt from notices), a as (
 select n.*,p.player_id from tokens n join player_aliases p on
 p.first_seen<n.available_at and length(p.n)>=6 and contains(n.txt,p.n))
select transaction_id,any_value(transaction_date) effective,any_value(available_at) known,
any_value(team_id) team_id,any_value(transaction_type) action,min(player_id) player_id
from a group by transaction_id having count(distinct player_id)=1;
create table salary_evidence as
select s.*,prior_season_id,retrospective_id,case when s.salary is null then 'unknown' when s.salary=0 then 'reported zero' else 'reported' end amount_status,
'USD' currency,'season salary, cap treatment unknown' compensation_type,
null::timestamptz available_at from h.main.salaries s left join salary_queue a using(season,team_id,bbref_id);
create table injury_observations as
select r.*,l.candidate,l.evidence,case when r.player_name is null then 'placeholder'
when reason ilike '%G League%' then 'assignment' when reason ilike '%rest%' and reason not ilike '%injury%' then 'rest'
when reason ilike '%suspend%' or reason ilike '%suspension%' then 'suspension'
when reason ilike '%personal%' then 'personal' when reason ilike '%injury%' or reason ilike '%illness%' then 'medical'
else 'other or unknown' end label
from h.main.reports r left join links l using(player_name,team_id,published_at);
create table injury_episodes as
select game_date,team_id,player_name,label,min(published_at) first_seen,max(published_at) last_seen,
count(*) reports,count(distinct status) statuses from injury_observations where player_name is not null group by all;
create table reporting as
with sides as (select season,game_id,start_time,unnest([home_team_id,away_team_id]) team from h.main.games
where season between 2015 and 2026 and competition in ('regular_season','playoffs'))
select s.*,countif(r.player_name is not null)>0 reported,countif(r.reason='NOT YET SUBMITTED') placeholders
from sides s left join h.main.reports r on r.game_id=s.game_id and r.team_id=s.team and r.published_at<s.start_time and r.provider='league_report'
group by all;
create macro reports_at(t,expanded) as table
select * exclude(candidate,evidence),case when expanded then coalesce(player_id,candidate) else player_id end analysis_id
from injury_observations where published_at<t and (evidence is null or evidence<published_at);
create macro roster_at(t) as table
select * exclude(valid_until) from employment_intervals where valid_from<t and (valid_until is null or valid_until>=t);
-- Exact roster support plus initial/surname blocking and a conservative suffix key.
create macro rootname(s) as regexp_replace(norm(s),'(jr|iii|ii|sr)$','');
create temp table pool as select distinct player_id,team_id,available_at,game_date,norm(display_name) n,
left(norm(display_name),1)||right(rootname(display_name),4) block from h.main.roster_evidence where competition!='all_star' and player_id is not null;
create table identity_candidates as
with c as (select t.leg,r.player_id pid,r.team_id,r.game_date,r.available_at ev,
norm(t.player)=r.n exact_name,rootname(t.player)=rootname(r.n) suffix,
jaro_winkler_similarity(norm(t.player),r.n) sim,t.move_date-r.game_date gap,
r.team_id=t.from_team_id origin_ok
from trade_edges t join pool r on left(norm(t.player),1)||right(rootname(t.player),4)=r.block
where r.game_date<t.move_date and r.game_date>=t.move_date-730 and r.available_at<t.available_at)
select leg,pid,min(gap) gap,arg_min(origin_ok,gap) origin_ok,
count(distinct team_id) filter(where gap=min_gap) last_teams,
max(ev) ev,max(sim) sim,bool_or(exact_name) exact_name,bool_or(suffix) suffix,count(*) support
from (select *,min(gap) over(partition by leg,pid) min_gap from c)
group by leg,pid;
create table windows as
with raw as (
select leg,w,r.player_id pid,r.team_id,r.game_date,from_team_id, candidate_id,
dense_rank() over(partition by leg,w order by game_date desc) rk
from trade_edges t cross join unnest([30,60,90,120,180,270,365,540,730]) a(w)
left join roster r on norm(t.player)=r.n and r.game_date<t.move_date and r.game_date>=t.move_date-w and r.available_at<t.available_at)
select leg,w,case when count(distinct pid)=1 and countif(rk=1)=1 and max(team_id) filter(rk=1)=max(from_team_id) then max(pid) end proposed
from raw group by leg,w;
create table correction_ledger as
select leg,trade_id,move_date,player,origin,destination,asset,package_id,new_origin,new_destination,
kind,decision,url,sha256(concat_ws('|',url,move_date,player,kind,new_origin,new_destination)) evidence_hash,
'VERIFIED' tier, 'case review, retrospective' resolution_method, 'AB-1' version_id,
timestamptz '2026-12-27 16:35:00+00' recorded_at, null::timestamptz available_at
from trade_edges join 'warehouse/history_ab/rulings.csv' using(trade_id,player,move_date);
create table historical_truth as
select t.* exclude(origin,destination,asset,package_id,from_team_id,to_team_id),
coalesce(new_origin,t.origin) origin,coalesce(new_destination,t.destination) destination,
coalesce(kind,t.asset) asset,case when decision='package' then '20-27|linked' else t.package_id end package_id,
coalesce(a.team_id,t.from_team_id) from_team_id,coalesce(b.team_id,t.to_team_id) to_team_id,
coalesce(c.tier,'REVIEW_REQUIRED') tier
from trade_edges t left join correction_ledger c using(leg,origin,destination,asset)
left join h.main.team_aliases a on c.new_origin=a.alias left join h.main.team_aliases b on c.new_destination=b.alias;
create table draft_rights_intervals as select leg,move_date as effective_from,null::date effective_until,
player,to_team_id,package_id,null::timestamptz available_at from historical_truth where asset='rights';
create macro movements_at(t) as table select leg,trade_id,move_date,origin,destination,incumbent,available_at
from trade_edges where available_at<t;
create table adjudication_cases as
select t.leg,t.trade_id,t.move_date,t.player,t.origin,t.destination,m.audit_reason,t.method,t.official,t.text_sources,
case when t.from_team_id=t.to_team_id then 'CONTRADICTED' when t.incumbent is not null then 'SUPPORTED'
when m.audit_reason='extended window agreement' then 'REVIEW_REQUIRED' else 'UNRESOLVED' end initial_tier,
case when c.leg is not null then c.decision else 'pending' end ruling,
row_number() over(partition by t.season,initial_tier,t.official>0 order by sha256(t.package_id||t.player)) blind_rank
from transaction_assets t left join moves m using(trade_id,move_date,player,origin,destination)
left join correction_ledger c on c.leg=t.leg;
