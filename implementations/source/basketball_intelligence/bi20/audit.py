from common import *
import pandas as pd,numpy as np
db=connect();q=db.execute
q(f"""create view hits as from '{out}/events*.parquet';
create view r as from '{out}/search.parquet';
create view p as from '{out}/passing.csv';
create table paths as select a.season,a.team,a.comp,a.tier,a.j player,a.passer start_id,b.j end_id,least(a.credits,b.credits) capacity
from p a join p b using(season,team,comp,tier) where a.j=b.passer and a.passer<>b.j;
copy (select season,team,comp,tier,player,count(*) possible_paths,sum(capacity) potential from paths group by all order by all) to '{out}/brokerage.csv' (header);
copy (select season,comp,tier,label,count(*) attempts,sum(hit) makes,sum(ast) marked,count(passer) resolved,avg(v*pneutral) quality,avg(if(sec<=4,1,0)) end_period
from '{out}/shots.parquet' group by all order by all) to '{out}/labels.csv' (header);
copy (with a as (select id,arm,sum(w) fga from hits group by all),
b as (select id,arm,metric,exposure_attempts,conversion,quality,direct_records from '{out}/profiles.csv'),
c as (select r.id,r.metric,x.arm,x.fga,coalesce(b.exposure_attempts,0) n,quality,conversion,direct_records
from r cross join lateral (select * from a where a.id=r.id) x left join b on b.id=x.id and b.metric=r.metric and b.arm=x.arm
where not (season=2015 and r.metric='cut'))
select id,metric,arm,fga,n,if(fga>=20,n/fga,null) fraction,if(n>=20,quality,null) quality,if(n>=20,conversion,null) conversion,coalesce(direct_records,0) direct_records from c order by all) to '{out}/mix.csv' (header)""")
assert not q("from hits where passer=i and arm=0").fetchone()
assert not q("select id,game_id,action_id from hits group by all having count(*)>1").fetchone()
print(q(f"""select sum(fga),sum(marked),sum(linked),sum(cut),sum(lob) from '{out}/flow.csv'""").fetchone())
d=q('from r order by overall').df()
for k,r in [('main',d),('magnitude',d.sort_values('mag_rank')),('strict',d.query("comp=='regular_season' and tier=='strict'"))]:
 print(k,r.head(50).metric.value_counts().to_dict(),int(r.head(50).repeated.sum()))
print(q('select countif(p<=.05),countif(confirmed),countif(testable),max(posh+negh),min(p),min(q) from r').fetchone())
assert not q(f"""select id from r join (select id,metric,100*sum(if(arm=1,n,-n)) d from '{out}/mix.csv' group by all) m using(id,metric) where abs(deltaf-m.d/r.mf)>1e-6""").fetchone()
print('arm and event counts verified')
