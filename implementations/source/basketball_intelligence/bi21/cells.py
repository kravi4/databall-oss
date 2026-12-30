from base import *
q(f"create view ids as from '{v}/ids.csv'; create view folds as from '{v}/splits.csv'")
for y in range(2015,2027):
 cols=metrics+['points','quality','attempts','direct']
 q(f"""create or replace table e as select id,game_id,k,arm,{','.join('sum('+k+') '+k for k in metrics)},sum(hit*v) points,sum(pneutral*v) quality,count(*) attempts,countif(passer=i) direct
 from '{v}/events{y}.parquet' group by all;
 create or replace table x as select id,game_id,k,i,j,team,season,tier,comp,ir,jr,fold,n0,n1,p.p0,p.p1,least(n0,n1) m,arm,if(arm=1,n1,n0) n
 from '{old}/pairs{y}.parquet' p join ids using(season,team,comp,tier,i,j) join folds using(game_id) cross join (values (0),(1)) a(arm)
 where k>=1 and least(n0,n1)>0;
 create or replace table c as select x.*,{','.join(f'coalesce({k},0) {k}' for k in cols)} from x left join e using(id,game_id,k,arm);
 copy (from c order by id,game_id,k,arm) to '{d}/cell{y}.parquet' (format parquet)""")
 assert not q(f"""select id,game_id from c join '{v}/game{y}.parquet' g using(id,game_id) group by all having sum(m)/2<>min(mass) or {' or '.join(f'abs(sum(c.{k}*m/n) filter(arm={a})-min(g.{k}{a}))>1e-7' for k in metrics for a in [0,1])}""").fetchone()
 print(y,q('select count(*),sum(n),sum(attempts) from c').fetchone(),flush=True)
