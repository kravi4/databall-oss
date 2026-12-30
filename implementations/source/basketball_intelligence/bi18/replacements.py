from common import *
db=connect();q=db.execute
q(f"""create table ids as from '{out}/ids.parquet';
""")
for y in range(2015,2027):
 q(f"""create or replace view current_blocks as from '{out}/block{y}.parquet';
 create or replace table games as
 select a.id,a.game_id,b.rep,sum(a.n) n1,sum(b.n) n0,
 sum(least(a.n,b.n)) m,
 {','.join(f'sum(least(a.n,b.n)*(a.{x}/a.n-b.{x}/b.n)) d{x}' for x in ['points','s','tp'])}
 from current_blocks a join current_blocks b using(id,game_id,k,h1,h2,h3)
 where a.k>=1 and a.arm=1 and b.arm=0 and b.rep is not null group by all;
 copy (with stats as (select id,rep,count(*) ngame,sum(n1) a,sum(n0) b,sum(m) mass,sum(m)^2/sum(m*m) ess,
 (ngame>=10 and least(a,b)>=200 and ess>=8) ok,
 {','.join(f'if(ok,100*sum(d{x})/mass,null) d{x}' for x in ['points','s','tp'])}
 from games group by all)
 select s.*,i.season,i.team,i.i,i.j,i.tier,i.comp,
 {','.join(f'if(ok,100*sqrt(s.ngame/(s.ngame-1)*sum((g.d{x}-g.m*s.d{x}/100)^2))/s.mass,null) se_{x}' for x in ['points','s','tp'])}
 from stats s join ids i using(id) join games g using(id,rep) group by s.id,s.rep,s.ngame,s.a,s.b,s.mass,s.ess,s.ok,s.dpoints,s.ds,s.dtp,i.season,i.team,i.i,i.j,i.tier,i.comp order by s.id,s.rep) to '{out}/swap{y}.parquet' (format parquet)""")
 print(y,flush=True)
q(f"copy (from '{out}/swap*.parquet' where ok order by id,rep) to '{out}/replacements.csv' (header)")
