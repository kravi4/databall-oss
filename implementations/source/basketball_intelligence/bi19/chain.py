from common import *
import pandas as pd,json
db=connect();q=db.execute
manifest=Path('../../var/foundation1/inventory/manifest.json')
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==next(x.split()[0] for x in Path('../../foundation/evidence/inventory.sha256').read_text().splitlines() if x.endswith('/manifest.json'))
opt=pd.DataFrame(json.loads(manifest.read_text()))[['game_id','permission','provider','season_end']]
opt=opt[opt.provider.isin(['SportVU-cache','Game Pulse'])]
assert set(opt.permission)=={'unverified'}
db.register('opt',opt)
q(f"""create table games as select distinct season,game_id from controls;
copy (select season,count(distinct g.game_id) games,count(distinct o.game_id) metadata_games,0 authorized from games g left join opt o on g.game_id=o.game_id and g.season=o.season_end group by all order by season) to '{out}/optical.csv' (header);
create table a as select c.game_id,c.control,c.season,c.team_id,c.competition comp,c.tier_a tier,c.control_points pts,c.attempts,c.loss,c.prior_rebounds reb
from controls c join '{old}/keys*.parquet' r using(game_id,control) where keep;
create table nodes as select s.season,s.game_id,s.control,s.action_id,s.j,s.v,s.z,s.family,s.hit,coalesce(l.description ilike '% AST)%',false)::int ast,l.order_index,l.sec,l.period,
s.v*s.hier q,s.v*s.hit pts,
count(*) over(partition by s.game_id,s.control,l.order_index) tied
from '{out}/shot*.parquet' s join links l using(game_id,action_id);
create table chain as select *,row_number() over(partition by game_id,control order by order_index,action_id) step,
max(if(tied>1 or order_index is null,1,0)) over(partition by game_id,control) uncertain,
lag(action_id) over(partition by game_id,control order by order_index,action_id) previous
from nodes;
copy (select * exclude(previous),if(uncertain=0,previous,null) previous_action from chain order by game_id,control,step) to '{out}/actions.parquet' (format parquet);
create table agg as with s as (select game_id,control,count(*) n,sum(pts) fg,sum(q) xg,max(uncertain) flag,
 sum(if(step=1 and uncertain=0,q,0)) init,sum(if(step>1 and uncertain=0,q,0)) later,
 sum(if(uncertain=1,q,0)) unknown from chain group by all),
ft as (select game_id,control,sum(pts) ft from events where action_type='Free Throw' group by all)
select a.*,coalesce(n,0) n,coalesce(fg,0) fg,coalesce(xg,0) xg,coalesce(ft,0) ft,coalesce(init,0) init,coalesce(later,0) later,coalesce(unknown,0) unknown
from a left join s using(game_id,control) left join ft using(game_id,control);
copy (select *,fg-xg residual from agg order by game_id,control) to '{out}/controls.parquet' (format parquet);
copy (select season,comp,tier,count(*) n,sum(pts) pts,sum(fg) fg,sum(ft) ft,sum(init) init,sum(later) later,sum(unknown) unknown,sum(fg-xg) residual,countif(loss) losses,sum(reb) rebounds,countif(attempts>1) repeat_attempts
from agg group by all order by all) to '{out}/account.csv' (header)""")
assert q("select count(*),count(distinct (game_id,control)),sum(n) from agg").fetchone()==(2656895,2656895,2434129)
assert not q("from agg where pts<>fg+ft or n<>attempts or abs(xg-init-later-unknown)>1e-8").fetchone()
assert not q("select game_id,action_id from chain group by all having count(*)>1").fetchone()
print(q("select count(*),sum(pts),sum(ft),countif(attempts>1),countif(unknown>0) from agg").fetchall())
