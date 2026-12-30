from common import *
db=connect();q=db.execute
q(f"""create view shots as from '{out}/shots.parquet';
create table past as with t as (select season,v,z,cell,late,sum(hit) h,count(*) nn from shots where tier='strict' and comp='regular_season' group by all)
select y as season,v,z,cell,late,sum(h) h,sum(nn) nn from t cross join range(2016,2027) y(y) where season<y group by all;
create table diag as select *, (coalesce(h,0)+40*pspace)/(coalesce(nn,0)+40) ptime from shots left join past using(season,v,z,cell,late);
copy (select season,tier,comp,game_id,count(*) n,
{','.join(f'sum((p{x}-hit)^2) b_{x}' for x in ['value','zone','space','time','neutral','person'])}
from diag group by all order by all) to '{out}/ablation.csv' (header);
copy (select season,tier,comp,family,count(*) n,sum(hit) makes,avg(pneutral) pred,avg(hit) actual from diag group by all order by all) to '{out}/family.csv' (header)""")
print(q("select family,count(*),avg(hit),avg(pneutral) from diag where season>2015 and tier='strict' and comp='regular_season' group by all").fetchall())
print(q("select avg((ptime-hit)^2) from diag where season>2015 and tier='strict' and comp='regular_season'").fetchall())
