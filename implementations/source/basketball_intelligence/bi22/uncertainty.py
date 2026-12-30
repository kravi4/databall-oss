from base import *
rng=np.random.default_rng(2222)
g=q(f"""with s as (select id,game_id,sum((2*arm-1)*qual) quality,sum((2*arm-1)*(pts-qual)) finishing,
sum(if(z=1,(2*arm-1)*fga,0)) rim,sum(if(v=3,(2*arm-1)*fga,0)) perimeter from '{d}/shotgame.parquet' group by all)
select g.*,coalesce(quality,0) xg,coalesce(finishing,0) execution,coalesce(rim,0) close2,coalesce(perimeter,0) outside from '{d}/games.parquet' g left join s using(id,game_id) order by id,game_id""").df()
ids=pd.read_csv(v/'ids.csv').set_index('id')
z=pd.DataFrame(index=ids.index);m=ids.mass
for k in ['total','rec','xg','execution','close2','outside']:
 rate=100*g.groupby('id')[k].sum()/m
 z[k]=rate;n=g.groupby('id').size()
 z[k+'_se']=np.sqrt((100*g[k]-g.mass*g.id.map(rate)).pow(2).groupby(g.id).sum()*n/(n-1))/m
 h=g.groupby(['id','opp'])[[k,'mass']].sum().reset_index()
 h['loo']=100*(h.id.map(g.groupby('id')[k].sum())-h[k])/(h.id.map(m)-h.mass)
 z[k+'_min']=h.groupby('id').loo.min();z[k+'_max']=h.groupby('id').loo.max()
np.testing.assert_allclose(z.xg,pd.read_csv(d/'composition.csv').qual,atol=1e-6)
save(z.reset_index(),'influence')
b=pd.read_csv(d/'brier.csv')
print('Brier',np.average(b.iloc[:,2:],axis=0,weights=b.n))
q(f"""copy (select season,floor(ph*10) decile,count(*) n,avg(hit) observed,avg(ph) predicted from '{d}/quality.parquet' group by all order by all) to '{d}/calibration.csv' (header)""")
l=pd.read_csv(d/'lineup_games.csv')
s=l.query("tier=='strict' and comp=='regular_season'")
f=pd.read_csv(parent/'transport.csv').merge(pd.read_csv(d/'predictions.csv'),left_on=['id_after','season','metric'],right_on=['id','season','metric'])
rows=[]
def ci(name,base,new):
 gains=base-new
 a=gains.to_numpy();boot=np.mean(rng.choice(a,(10000,len(a))),axis=1)
 rows.append([name,len(gains),a.mean(),*np.quantile(boot,[.025,.975])])
for k in ['incumbent','pair_loss','nonlinear_loss']:
 ci(k,s.groupby('season').sse.sum()/s.groupby('season').n.sum(),s.groupby('season')[k].sum()/s.groupby('season').n.sum())
for k in ['full','players','no_pair']:
 ci(k,f.deltaf.pow(2).groupby(f.season).mean(),(f.deltaf-f[k]).pow(2).groupby(f.season).mean())
save(pd.DataFrame(rows,columns='model years mse_gain lower upper'.split()),'paired')
print(rows)
