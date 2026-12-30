"""Post-hoc discovery-only direct-credit screen, frozen separately from primary."""
from base import *
x=pd.read_csv(d/'locked.csv')
g=q(f"""select id,metric,count(*) credits,count(distinct game_id) games,sum(w) weight
from (select * from '{v}/events*.parquet' join '{v}/splits.csv' using(game_id) where fold<6 and passer=i and arm=1)
unpivot(flag for metric in (cut,dunk,layup,lob,rim)) where flag=1 group by all order by all""").df()
z=x.merge(g,on=['id','metric']).query('games>=3 and delta>0').copy()
z['strength']=100*z.weight/(z.m+100)*np.sqrt(z.games/(z.games+3))*z.delta.clip(upper=1)
z=z.sort_values(['strength','id','metric'],ascending=[False,True,True])
z['credit_rank']=z.groupby('metric').cumcount()+1
z['direct_order']=z.credit_rank.rank(method='first')
save(z[['id','metric','credits','games','weight','strength','credit_rank','direct_order']],'direct')
