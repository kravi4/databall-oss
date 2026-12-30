from base import *
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
x=pd.read_csv(parent/'investigations.csv',low_memory=False)
x=x.query("tier=='strict' and comp=='regular_season' and not (season==2015 and metric=='cut')").copy()
x['pair']=x.i.astype(str)+'-'+x.j.astype(str)
x['role']=x.ir+x.jr
x['cold']=x.season==x.groupby(['metric','pair']).season.transform('min')
x['coach']=x.coach.fillna('unknown')
x=x.sort_values(['season','metric','id']).reset_index(drop=True)
# Carry only previous observed team context into the deployment proxy.
full=['i','j','pair','team','coach','role','season']
parts=[];states={}
for k in metrics:
 z=x[x.metric==k].copy()
 for y in sorted(z.season.unique())[1:]:
  train=z[z.season<y];test=z[z.season==y].copy()
  history=train.drop_duplicates('pair',keep='last').set_index('pair')
  priorctx=test[['pair','i','j']].copy()
  for field in ['team','coach','role']:priorctx[field]=test.pair.map(history[field]).fillna('unknown')
  priorctx['season']=y
  for label,fields in [('full',full),('players',['i','j']),('no_pair',[a for a in full if a!='pair'])]:
   vec=DictVectorizer()
   def design(a):return a[fields].astype(str).to_dict('records')
   X=vec.fit_transform(design(train))
   mod=Ridge(alpha=12,solver='lsqr',tol=1e-7).fit(X,train.deltaf,sample_weight=train.mf/300)
   key=f"{k}_{y}_{label}"
   states[key]=np.r_[mod.intercept_,mod.coef_]
   states[key+"_terms"]=np.array(["intercept"]+vec.feature_names_)
   test[label]=mod.predict(vec.transform(design(priorctx)))
  parts.append(test[['id','season','metric','deltaf','full','players','no_pair','cold']])
pred=pd.concat(parts)
save(pred,'predictions')
f=pd.read_csv(parent/'transport.csv').merge(pred,left_on=['id_after','season','metric'],right_on=['id','season','metric'],validate='1:1')
np.testing.assert_allclose(f.deltaf,f.deltaf_after)
assert len(f)==24689
def scores(label,g,cols):
 return [[label,k,len(g),np.sqrt(((g[k]-g.deltaf)**2).mean())] for k in cols]
loss=[]
for label,g in [('all',f),*[(field+str(k),g) for field in ['moved','staff','role_changed','metric','season'] for k,g in f.groupby(field)]]:
 loss+=scores(label,g,['zero','nb','pool_before','deltaf_before','full','players','no_pair'])
pred['zero']=0
for cold,g in pred.groupby('cold'):loss+=scores('cold'+str(cold),g,['zero','full','players','no_pair'])
save(pd.DataFrame(loss,columns=['scope','model','n','rmse']),'transfer')
print(loss[:7],loss[-8:])

np.savez_compressed(d/'ridge.npz',**states)
