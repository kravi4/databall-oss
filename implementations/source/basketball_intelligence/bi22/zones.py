from base import *
from scipy.special import rel_entr
from sklearn.linear_model import Ridge
q(f"""create table a as select id,arm,e.game_id,z,e.v,sum(w) fga,sum(w*e.hit*e.v) pts,sum(w*e.v*basep) geo,sum(w*e.v*pt) qual,sum(w*e.v*ph) person
 from '{v}/events*.parquet' e join '{d}/quality.parquet' s using(game_id,control,action_id) group by all;
 copy (from a order by all) to '{d}/shotgame.parquet' (format parquet)""")
x=q('select id,arm,z,v,sum(fga) att,sum(pts) pts,sum(geo) geo,sum(qual) qual,sum(person) person from a group by all order by all').df()
ids=pd.read_csv(v/'ids.csv').set_index('id')
b=x.set_index(['id','z','v','arm']).unstack().fillna(0)
b.columns=[m+str(t) for m,t in b.columns]
b=b.reset_index()
baseval=b.pts0/b.att0.replace(0,np.nan)
b['volume']=(b.att1-b.att0)*baseval.fillna(0)
b['conversion']=(b.pts1-b.att1*baseval).fillna(0)
b['unsupported']=b.pts1*(b.att0==0)
save(b,'zones')
a=b.groupby('id').sum().reindex(ids.index,fill_value=0)
o=pd.DataFrame(index=ids.index)
for k in ['volume','conversion','unsupported']:o[k]=100*a[k]/ids.mass
for k in ['att','pts','geo','qual','person']:o[k]=100*(a[k+'1']-a[k+'0'])/ids.mass
np.testing.assert_allclose(o.att,ids.m02,atol=1e-6)
np.testing.assert_allclose(o.pts,o.volume+o.conversion+o.unsupported,atol=1e-6)
o['difficulty']=o.qual-o.geo;o['execution']=o.pts-o.qual
p=[]
for t in [0,1]:
 w=b.pivot_table(index='id',columns='z',values='att'+str(t),aggfunc='sum').reindex(ids.index).fillna(0)
 o['missing'+str(t)]=w[0]/w.sum(axis=1)
 o['rim'+str(t)]=100*w[1]/ids.mass
 o['three'+str(t)]=100*b[b.v==3].groupby('id')['att'+str(t)].sum().reindex(ids.index,fill_value=0)/ids.mass
 w=w.drop(columns=0)
 p.append(w.div(w.sum(axis=1),axis=0).values)
 o['hhi'+str(t)]=(p[t]**2).sum(1)
m=(p[0]+p[1])/2
o['js']=(rel_entr(p[0],m)+rel_entr(p[1],m)).sum(1)/2
# Transport on an explicit tree, two three-point branches share a parent.
delta=p[1]-p[0]
o['transport']=np.abs(delta).sum(1)+np.abs(delta[:,:3].sum(1))
assert o.js.dropna().between(0,np.log(2)+1e-9).all()
save(o.reset_index(),'composition')
# Multivariate centered-log-ratio regression conditional on observed arms.
a=o.dropna().index
X=pd.get_dummies(ids.loc[a,['ir','jr','season','comp','tier']],columns=['ir','jr','season','comp','tier'],dtype=float)
D=np.log((p[1]+.005)/(p[0]+.005));D-=D.mean(1,keepdims=True)
Y=pd.DataFrame(D,index=ids.index).loc[a]
coef=Ridge(alpha=10).fit(X,Y,sample_weight=ids.loc[a].mass/100)
assert np.max(abs(coef.coef_.sum(0)))<1e-7
save(pd.DataFrame(np.vstack([coef.intercept_,coef.coef_.T]),index=['intercept',*X.columns]).rename_axis('term').reset_index(),'clr')
print(len(a),o[['js','transport','missing0','missing1']].median())
