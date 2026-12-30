from base import *
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
rng=np.random.default_rng(2121)
x=pd.read_csv(d/'investigations.csv')
j=x[x.testable|((x.delta==0)&x.eligible&(x.gh>=3)&(x.essh>=2)&(x.mh>=20))]
e=j.pivot(index='id',columns='metric',values='nb').dropna()
h=j.pivot(index='id',columns='metric',values='deltah').loc[e.index]
names=pd.read_csv(v/'ids.csv').set_index('id').loc[e.index]
def embed(a):
 return ((a-a.mean())/a.std()).clip(-4,4).to_numpy()
X=embed(e);Y=embed(h)
def model(X,seed=2121):return KMeans(6,n_init=10,random_state=seed).fit(X)
km=model(X)
label=km.labels_
names['cluster']=label;names['held_cluster']=km.predict(Y)
names['intensity']=X.mean(1)
keys=['team','season','tier','comp']
for k,col in [('i','outgoing'),('j','incoming')]:
 s=names.groupby(keys+[k]).intensity
 names[col]=(s.transform('sum')-names.intensity)/(s.transform('size')-1)
names['complement']=names.intensity-(names.incoming+names.outgoing)/2
names['redundancy']=names.intensity.clip(upper=0)*(-1)*(names.outgoing.gt(0)&names.incoming.gt(0))
save(names.reset_index(),'edges')
save(e.assign(cluster=label).groupby('cluster').mean().join(h.assign(cluster=label).groupby('cluster').mean(),rsuffix='_held').assign(n=np.bincount(label)).reset_index(),'centroids')
s=names.reset_index().query("comp=='regular_season' and tier=='strict'").copy()
p=['season','i','j'];s=s[~s.duplicated(p,keep=False)];t=s.assign(season=s.season+1).merge(s,on=p)
print(len(names),ari(label,model(X,71).labels_),ari(label,names.held_cluster),ari(label,rng.permutation(names.held_cluster)),len(t),ari(t.cluster_x,t.cluster_y))
print(pd.read_csv(d/'centroids.csv').round(2).to_string(index=False))
