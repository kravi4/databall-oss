create or replace temp table credits as
select r.game_id,r.control,r.action_id,r.person_id,r.pts,r.action_type in ('Made Shot','Missed Shot') shot,
r.team_id,r.period,r.special,l.ten_ok and l.actor_ok and l.order_ok and not l.tied_sub good,
list_sort(if(l.team_id=e.home_team_id,l.home5,l.away5)) own,
list_sort(if(l.team_id=e.home_team_id,l.away5,l.home5)) opp
from (from revised where season=YEARVAL and control is not null) r
left join (from lineups where season=YEARVAL) l using(game_id,action_id)
left join (from links where season=YEARVAL) e using(game_id,action_id);
create or replace temp table sample as
with obs as (select game_id,control,sum(pts) pts,countif(shot) shots,
bool_and(coalesce(good and not special,false)) ok,min(own) own,max(own) own2,min(opp) opp,max(opp) opp2,
min(team_id) t1,max(team_id) t2,min(period) p1,max(period) p2 from credits group by all),
base as (select d.season,d.game_id,d.control,d.team_id team,d.competition comp,d.tier_a tier,list_sort(d.canonical_offense) five,
coalesce(d.legal and list_unique(five)=5 and list_unique(d.canonical_defense)=5 and len(list_intersect(five,d.canonical_defense))=0,false) eligible,
coalesce(d.after_gap=0 and d.linked_admin=0 and d.side_only=0 and d.suspect=0 and coalesce(o.pts,0)=d.control_points and coalesce(o.shots,0)=d.attempts
and (o.game_id is null or (o.ok and o.own=five and o.own2=five and o.opp=list_sort(d.canonical_defense) and o.opp2=o.opp
and o.t1=d.team_id and o.t2=o.t1 and o.p1=d.period_no and o.p2=o.p1)),false) keep
from ledger d left join obs o using(game_id,control) where season=YEARVAL and tier_a!='hold'),
rolemap as (select team,map(list(pid),list(rolecode)) roles from pos where season=YEARVAL group by team)
select b.*,list_transform(five,lambda z:roles[z]) codes,coalesce(list_count(codes)=5,false) complete
from base b left join rolemap using(team) where eligible;
