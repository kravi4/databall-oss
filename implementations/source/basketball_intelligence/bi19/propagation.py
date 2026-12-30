from common import *
db=connect();q=db.execute
q(f"""create table c as from '{out}/controls.parquet';
create table a as select x.*,c.comp,c.tier,c.pts y,least(step,3) stage from '{out}/actions.parquet' x join c using(game_id,control,season) where uncertain=0;
create table startval as select yy season,avg(pts) v0 from c cross join range(2016,2027) t(yy) where season<yy and comp='regular_season' and tier='strict' group by all;
create table cells as with totals as (
select season,stage,v,z,family,count(*) n,sum(y) total from a where comp='regular_season' and tier='strict' group by all)
select yy season,stage,v,z,family,sum(n) n,sum(total) total from totals cross join range(2016,2027) t(yy) where season<yy group by all;
copy (from cells order by all) to '{out}/states.csv' (header);
create table transitions as with scored as (
select a.*,v0,(coalesce(total,0)+100*v0)/(coalesce(n,0)+100) val from a join startval using(season) left join cells using(season,stage,v,z,family))
select *,val-lag(val,1,v0) over(partition by game_id,control order by step) value_change,
if(step=max(step) over(partition by game_id,control),y-val,0) final_error
from scored;
copy (select season,game_id,control,action_id,previous_action,j,step,v0,val,value_change,final_error from transitions order by game_id,control,step) to '{out}/changes.parquet' (format parquet);
create table balances as with t as (
select game_id,control,sum(value_change) movement,sum(final_error) err,min(val) filter(where step=1) first_val from transitions group by all)
select c.*,v0,coalesce(movement,0) gain,coalesce(err,pts-v0) tail_error,first_val from c join startval using(season) left join t using(game_id,control);
copy (select season,comp,tier,count(*) n,count(first_val) with_shot,avg(pts) ppp,avg(v0) prior_ppp,avg(gain) gain,avg(tail_error) tail_error,
avg((pts-first_val)^2) mse_first,avg((pts-v0)^2) filter(where first_val is not null) mse_prior
from balances group by all order by all) to '{out}/propagation.csv' (header)""")
assert not q('from balances where abs(pts-v0-gain-tail_error)>1e-8').fetchone()
print(q("""select count(*),count(first_val),sqrt(avg((pts-first_val)^2)),sqrt(avg((pts-v0)^2) filter(where first_val is not null))
from balances where comp='regular_season' and tier='strict'""").fetchall())
