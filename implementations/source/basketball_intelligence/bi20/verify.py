"""Second calculation from BI17 possession keys and BI18 shot marks."""
from common import *
import pandas as pd,numpy as np
from scipy.stats import binom
def recount(db,r):
 y=int(r.season);k=r.metric;num=int(r.id)
 if k not in metrics or y not in range(2015,2027):raise ValueError('scope')
 if k=='cut' and y==2015:raise ValueError('cut label absent in 2015')
 q=db.execute
 q(f"""create or replace table pair as select * from '{out}/ids.csv' where id={num}""")
 q(f"""create or replace table arms as with a as (
 select a.game_id,a.control,a.five,a.team,p.i,p.j,c.period_no,c.b,c.e,c.defense_team_id opp,
 list_contains(a.five,p.i)::int arm,
 len(list_filter(a.five,lambda z:roles[z]=p.ir)) k
 from '{old}/keys{y}.parquet' a join pair p on p.team=a.team join controls c on c.game_id=a.game_id and c.control=a.control join roles using(team)
 where a.keep and a.complete and list_contains(a.five,p.j) and p.comp=c.competition and p.tier=c.tier_a)
 select *,least(n1,n0)::double/if(arm=1,n1,n0) w from (select *,
 countif(arm=1) over(partition by game_id,k) n1,countif(arm=0) over(partition by game_id,k) n0 from a) where least(n0,n1)>0""".replace('join roles using(team)','join roles on roles.team=a.team'))
 events=q(f"""select a.game_id,a.control,s.action_id,a.arm,a.w,a.period_no period,l.sec,l.description,s.hit,s.v,s.pneutral,s.z,s.family,a.b,a.e,a.k,a.opp,
 coalesce(regexp_matches(lower(l.sub_type),'cutting'),false) cut,
 (s.family=1) dunk,(s.hit=1 and s.family=2 and coalesce(l.description ilike '% AST)%',false)) layup,
 coalesce(regexp_matches(lower(l.sub_type),'alley[- ]oop'),false) lob,(s.z=1) rim,
 u.passer,u.passer=a.i as direct
 from arms a join '{parentdir}/shots.parquet' s on s.game_id=a.game_id and s.control=a.control and s.j=a.j
 join links l on l.game_id=s.game_id and l.action_id=s.action_id
 join '{out}/shots.parquet' u on u.game_id=s.game_id and u.action_id=s.action_id
 order by a.game_id,a.control,s.action_id""").df()
 assert not events.duplicated(['game_id','action_id']).any()
 mass=q('select game_id,sum(w)/2 m from arms group by all order by game_id').df().set_index('game_id')
 for side in (0,1):
  chosen=events[events.arm==side]
  mass['a'+str(side)]=chosen[chosen[k]].groupby('game_id').w.sum().reindex(mass.index,fill_value=0.)
 mass['fold']=[split(x) for x in mass.index]
 original=q(f"select game_id,mass m,{k}0 a0,{k}1 a1,fold from '{out}/game{y}.parquet' where id={num} order by game_id").df().set_index('game_id')
 np.testing.assert_array_equal(mass.index,original.index)
 np.testing.assert_allclose(mass,original,atol=1e-8)
 for h,mask in [('',mass.fold<6),('h',mass.fold>=6),('f',mass.fold>=0)]:
  g=mass[mask]
  if len(g)==0:continue
  d=g.a1-g.a0;delta=100*d.sum()/g.m.sum()
  assert abs(delta-r['delta'+h])<1e-7
  if h=='h' and r.testable:
   p=binom.sf(((d*np.sign(r.delta))>1e-10).sum()-1,(d.abs()>1e-10).sum(),.5)
   assert abs(r.p-p)<1e-9
 g=mass
 boot=np.random.default_rng(2001).multinomial(len(g),np.ones(len(g))/len(g),2000)
 interval=np.quantile(100*(boot@(g.a1-g.a0).values)/(boot@g.m.values),[.025,.975])
 events['fold']=events.game_id.map(split)
 events['clock']=events.sec.map(lambda v:f'{int(v//60)}:{v%60:04.1f}')
 events['contribution']=events.w*(2*events.arm-1)*100/g.m.sum()*events[k]
 assert np.isclose(events.contribution.sum(),r.deltaf)
 return events,g,interval

def prepare(db,y):
 if not any(x[1]=='src' for x in db.execute('pragma database_list').fetchall()):db.execute("attach '../../var/databall.duckdb' as src (read_only)")
 db.execute("""create or replace table roles as select team,map(list(pid),list(code)) roles from
 (select teamid team,player_id pid,min(left(position,1)) code from src.main.season_rosters where end_year=? and left(position,1) in ('G','F','C') group by all having count(distinct left(position,1))=1) group by team""",[int(y)])
