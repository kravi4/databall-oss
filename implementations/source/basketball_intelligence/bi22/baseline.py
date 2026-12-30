from base import *
x=pd.read_csv(parent/'investigations.csv',low_memory=False)
assert x.id.nunique()==23075 and len(x)==115375 and not x.confirmed.any()
assert len(pd.read_csv(parent/'transport.csv'))==24689
for k,h in [('adaptive',23),('bare',32),('overall',23)]:
 assert x.nsmallest(50,k).hit.sum()==h
assert x.merge(pd.read_csv(parent/'direct.csv'),on=['id','metric']).nsmallest(50,'direct_order').hit.sum()==31
print('verified BI21 counts and top 50')
print(q(f"select z,v,count(*) from '{v}/shots.parquet' group by all order by all").fetchall())
print(q(f"select count(*),count(distinct (game_id,control)) from live").fetchone())
