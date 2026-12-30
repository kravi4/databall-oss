from base import *
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
# Match the retained additive predictions exactly. Each offensive pair
# enters once. Pool residual effects on previous seasons only.
z=q(f"""select season,game_id,tier,comp,five,count(*) n,sum(pts) pts,sum(rapm) rapm,sum(pts-rapm) err,
 sum((pts-rapm)^2) sse,sum((pts-aug)^2) incumbent from '{v}/team_predictions.parquet' join '{old}/keys*.parquet' using(game_id,control)
 group by all order by all""").df()
line,idx=np.unique(np.stack(z.five),axis=0,return_inverse=True)
ii,jj=np.triu_indices(5,1)
_,pairs=np.unique(line[:,ii].astype('int64')*10000000+line[:,jj],return_inverse=True)
mat=csr_matrix((np.ones(pairs.size),pairs.ravel(),np.arange(len(line)+1)*10))
z['pair']=np.nan;z['nonlinear']=np.nan
z['rate']=z.err/z.n
params={}
for y in range(2017,2027):
 a=(z.season<y)&(z.comp=='regular_season')&(z.tier=='strict');b=z.season==y
 m=Ridge(alpha=4000,fit_intercept=False,solver='lsqr',tol=1e-6).fit(mat[idx[a]],z.rate[a],sample_weight=z.n[a])
 params[str(y)]=m.coef_
 effects=m.coef_[pairs.reshape(-1,10)]
 z.loc[b,'pair']=effects.sum(1)[idx[b]]
 # Nonlinear tree ensemble uses only earlier residuals and pair experience.
 counts=np.asarray(mat[idx[a]].T@z.n[a].values)[pairs.reshape(-1,10)]
 features=np.column_stack([np.log1p(counts).mean(1),np.log1p(counts.min(1)),np.log1p(counts.max(1)),(counts==0).sum(1)])
 tree=HistGradientBoostingRegressor(max_iter=20,max_leaf_nodes=6,learning_rate=.05,random_state=2222,early_stopping=False)
 tree.fit(features[idx[a]],z.rate[a],sample_weight=z.n[a])
 params[str(y)+'_base']=tree._baseline_prediction
 for step,models in enumerate(tree._predictors):
  params[f'{y}_tree_{step}']=models[0].nodes
 z.loc[b,'nonlinear']=tree.predict(features[idx[b]])
 print(y,flush=True)
np.savez(d/'lineup.npz',line=line,pairs=pairs,**params)
z=z[z.season>=2017].copy()
for k in ['pair','nonlinear']:z[k+'_loss']=z.sse-2*z[k]*z.err+z.n*z[k]**2
db.register('res',z.drop(columns='five').assign(line_id=idx[(idx>=0)][-len(z):]))
q(f"copy res to '{d}/lineups.parquet' (format parquet)")
g=z.groupby(['season','tier','comp','game_id'])[['n','sse','incumbent','pair_loss','nonlinear_loss']].sum().reset_index()
save(g,'lineup_games')
s=g.query("tier=='strict' and comp=='regular_season'")
assert s.n.sum()==1756395
print('RMSE',np.sqrt(s[['sse','incumbent','pair_loss','nonlinear_loss']].sum()/s.n.sum()))
