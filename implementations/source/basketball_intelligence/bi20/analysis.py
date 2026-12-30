from common import *
import pandas as pd,numpy as np
db=connect();q=db.execute
q(f"""create view shots as from '{out}/shots.parquet';
create table passing as select season,team,comp,tier,passer,j,count(*) credits,sum(v) points,avg(v*pneutral) quality,avg(1-pneutral) shot_difficulty,sum(cut) cuts,sum(dunk) dunks,sum(lob) lobs
from shots where passer is not null group by all;
copy (from passing order by all) to '{out}/passing.csv' (header);
copy (select season,team,comp,tier,passer,sum(credits) credits,count(*) targets,-sum(share*ln(share)) entropy,1-max(share) retained_without_top_target
from (select *,credits/sum(credits) over(partition by season,team,comp,tier,passer) share from passing)
group by all order by all) to '{out}/connectivity.csv' (header);
copy (select s.season,s.game_id,s.control,s.action_id,s.passer,s.j,s.v,s.hit,s.label,s.sec,s.period,a.previous_action,c.value_change,c.final_error
from shots s join '{prior}/actions.parquet' a using(game_id,action_id,control) left join '{prior}/changes.parquet' c using(game_id,action_id,control) order by s.game_id,s.action_id) to '{out}/graph.parquet' (format parquet);
create view r as from '{out}/search.parquet';
create table gm as from '{out}/game*.parquet';
create view ev as from '{out}/events*.parquet';
create table defs as select c.season+1 season,c.defense_team_id opp,avg(c.control_points) def from controls c join '{old}/keys*.parquet' k using(game_id,control)
where keep and competition='regular_season' and tier_a='strict' group by all;
create table opp as select distinct game_id,season,team_id team,defense_team_id opp from controls;
create table env as select gm.*,if(def is null,'unknown',if(def<median(def) over(partition by i.season),'lower_allowed','higher_allowed')) context
from gm join '{out}/ids.csv' i using(id) join opp using(game_id,season,team) left join defs using(season,opp);
copy (select id,context,count(*) games,sum(mass) mass_total,{','.join(f'100*sum({k}1-{k}0)/sum(mass) d_{k}' for k in metrics)} from env group by all having count(*)>=10 and sum(mass)^2/sum(mass*mass)>=8 and least(sum(n1),sum(n0))>=200 order by all) to '{out}/opponent.csv' (header)""")
assert q("select count(*) from env").fetchone()==q("select count(*) from gm").fetchone()
assert q(f"select count(*),count(distinct (game_id,action_id)),sum(hit*v) from '{out}/graph.parquet'").fetchone()==(2434129,2434129,2593507)
assert not q('from shots where passer=j or (passer is not null and (not list_contains(five,passer) or hit=0))').fetchone()
print(q('select count(*),sum(credits),sum(points) from passing').fetchone(),flush=True)
q(f"""copy (select id,arm,metric,sum(w) exposure_attempts,sum(w*hit)/sum(w) conversion,sum(w*pneutral*v)/sum(w) quality,
sum(w*(passer=i)::int) direct_weight,countif(passer=i) direct_records
from ev unpivot (flag for metric in (cut,dunk,layup,lob,rim)) where flag=1 group by all order by all) to '{out}/profiles.csv' (header)""")
r=q('from r order by id,metric').df()
# Between-pair dispersion and role-specific means for retrospective estimation
r=r[~((r.season==2015)&(r.metric=='cut'))].copy()
group=['season','tier','comp','metric','ir','jr']
g=r.groupby(group)
tau=(g.deltaf.transform('var')-r.sef.pow(2).groupby([r[k] for k in group]).transform('mean')).clip(lower=0)
mu=g.deltaf.transform('mean')
r['pool']=(mu+(r.deltaf-mu)*(tau/(tau+r.sef**2)).fillna(0)).where(g.id.transform('size')>=20)
r[['id','metric','deltaf','sef','pool']].to_csv(out/'pooled.csv',index=False)
s=r.query("tier=='strict' and comp=='regular_season'").copy()
p=['season','metric','i','j']
a=s[~s.duplicated(p,keep=False)].copy()
a['season']+=1
h=a.merge(s[~s.duplicated(p,keep=False)],on=p,suffixes=('_before','_after')).dropna(subset=['pool_before'])
h['moved']=h.team_before!=h.team_after
h['staff']=np.where(h.coach_before.isna()|h.coach_after.isna(),'unknown',np.where(h.coach_before!=h.coach_after,'changed','same'))
h['role_changed']=(h.ir_before!=h.ir_after)|(h.jr_before!=h.jr_after)
h[p+['id_before','id_after','moved','staff','role_changed','pool_before','deltaf_before','deltaf_after']].to_csv(out/'transfer.csv',index=False)
def losses(x):
 y=x.deltaf_after
 return [len(x),np.sqrt(np.mean(y**2)),np.sqrt(np.mean((y-x.deltaf_before)**2)),np.sqrt(np.mean((y-x.pool_before)**2))]
rows=[['all','all']+losses(h)]
for k in ['season','moved','staff','role_changed','metric']:
 for v,x in h.groupby(k):rows.append([k,v]+losses(x))
pd.DataFrame(rows,columns='axis value n zero raw pooled'.split()).to_csv(out/'transfer_scores.csv',index=False)
print(rows[:1],rows[-12:],flush=True)
