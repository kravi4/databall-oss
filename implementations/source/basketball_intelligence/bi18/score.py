from common import *
db=connect()
q=db.execute
q(f"create view shots as from '{out}/shots.parquet'")
assert q("select count(*) from shots").fetchone()[0]==2434129
assert not q("from shots where pperson not between .000001 and .999999 or (season=2015 and abs(pperson-if(v=2,.5,.33))>1e-10)").fetchone()
for k,cols in [('value','v'),('zone','v,z'),('space','v,z,cell'),('neutral','v,z,cell,late,family'),('person','v,z,j')]:
 fields=cols.split(',')
 # Independent expanding history with future sentinel. No within-season labels.
 q(f"""create or replace table past as with train as (
 select season,{cols},sum(hit) h,count(*) n from shots where tier='strict' and comp='regular_season' group by all
 union all select 2027,{cols},99999,99999 from shots limit 5000000)
 select y.y as season,{cols},sum(h) h,sum(n) nn from train t cross join range(2016,2027) y(y) where t.season<=y.y-1 group by all""")
 assert not q(f"select * from past except all from '{out}/fit_{k}.parquet'").fetchone()
 assert not q(f"from '{out}/fit_{k}.parquet' except all select * from past").fetchone()
 q(f"""copy (select season,comp,tier,count(*) n,countif(z=0) missing,sum(hit) makes,avg((p{k}-hit)^2) brier,
 avg(-if(hit=1,ln(p{k}),ln(1-p{k}))) logloss,avg(p{k}-hit) bias,avg(v*p{k}) expected,avg(v*hit) actual
 from shots group by all order by all) to '{out}/score_{k}.csv' (header);
 copy (select season,comp,tier,floor(p{k}*10) bin,count(*) n,avg(p{k}) pred,avg(hit) observed from shots group by all order by all) to '{out}/cal_{k}.csv' (header)""")
 print(k,q(f"select count(*),avg((p{k}-hit)^2),avg(-if(hit=1,ln(p{k}),ln(1-p{k}))) from shots where season>2015 and comp='regular_season' and tier='strict'").fetchone(),flush=True)
q(f"""copy (select season,comp,tier,v,z,cell,count(*) n,avg(hit) observed,avg(pspace) spatial,avg(pneutral) neutral,avg(pperson) personalized from shots group by all order by all) to '{out}/surfaces.csv' (header)""")
