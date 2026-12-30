from common import *
db=connect();q=db.execute
q(f"""copy (select season,team_id,comp,tier,i source_id,source_name,j recipient_id,recipient_name,mode,
controls0 as controls_off,controls1 as controls_on,games0 as games_off,games1 as games_on,ess0 as ess_off,ess1 as ess_on,
FGA0 as weighted_fga_off,FGA1 as weighted_fga_on,shot_ok,B01 as points_per100_delta,B02 as fga_per100_delta,
quality as expected_pts_per_shot_delta,execution as conversion_residual_delta,zone as zone_value_delta,
eFG*100 as efg_change_pp,TS*100 as ts_change_pp,share*100 as attempt_share_change_pp,
TV as profile_total_variation,z1*100 as close_two_share_change_pp,z0*100 as unknown_share_change_pp,
team as team_pts_per100_delta,others as other_pts_per100_delta,team_se as team_cluster_se
from '{out}/directions.parquet' where mode='role' order by id) to '{out}/matched.csv' (header)""")
assert q(f"select count(*) from '{out}/matched.csv'").fetchone()[0]==23075
print(q(f"select recipient_name,round(expected_pts_per_shot_delta,4),round(team_pts_per100_delta,2) from '{out}/matched.csv' where source_id=1641705 and recipient_id in (1628368,1642264,1642844) and season=2026 and comp='regular_season' and tier='strict'").fetchall())
