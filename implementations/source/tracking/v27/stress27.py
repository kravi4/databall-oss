from oracles27 import *
from itertools import permutations,product
from collections import Counter
D=read('fixture');rng=np.random.default_rng(26);res=[];q=[]
base=json.load(gzip.open('baseline/predictions.json.gz'))['v17']
def arm(s):return 'v27' if len(s)==5 else ''.join(k for k in 'ABCDE' if k in s) if s else 'fusion'
tags=[arm([k for k,on in zip('ABCDE',b) if on]) for b in product(range(2),repeat=5)]
total=np.zeros((32,4));N=0
for u,l in sorted(D['data'].items()):
 v=json.load(gzip.open('runs/'+u+'.gz'))[0];v['v17']=base[u];a=m(v['v27']);y=l['labels'];sp=[s for s in D['spans'] if s['clip']==u and s['hz']==5]
 if sp:
  for mode in ['original','reverse','rotate_names','other_team','mirror','scale','camera','independent','shared','occlude','no_entry','unrelated','late']:
   z=[];mid=np.array([47,25]);shared=rng.normal(0,3,2)
   for j,f in enumerate(a):
    d={};noise=rng.normal(0,3,2)
    for n,(token,p) in f.items():
     if mode=='occlude' and rng.random()<.1 or mode=='no_entry' and any(s['indices'][0]==j+2 for s in sp):continue
     side=[k for k in f if k[0]==n[0]]
     if mode=='rotate_names':n=side[side.index(n)-1]
     if mode=='other_team':n=('A' if n[0]=='H' else 'H')+n[1:]
     if mode=='mirror':p=2*mid-p
     if mode=='scale':p=mid+1.15*(p-mid)
     if mode=='camera':p=noise+p
     if mode=='shared':p=shared+p
     if mode=='independent':p=rng.normal(0,3,2)+p
     d[n]=(token,p)
    z.append(d)
   if mode=='reverse':z=z[::-1]
   if mode=='unrelated':z=m(next(val for key,val in base.items() if key[:10]!=u[:10]))
   r=scores(z,y,sp,0 if mode=='late' else -2,0)
   res.append(dict(clip=u,mode=mode,held=r[0],hits=r[1]))
 tracks=[m(v[k]) for k in tags]
 for j in range(98):
  if not y[j+2]:continue
  truth=y[j+2]['true'];n=sorted(truth)
  if len(n)==10 and sum(k[0]=='A' for k in n)==5 and all(t[j].keys()==truth.keys() for t in tracks):
   P=np.array([[t[j][k][1] for k in n] for t in tracks]+[[truth[k] for k in n]])
   mat=np.linalg.norm(P[:,:,None]-P[:,None,:],axis=-1)
   idx=np.triu_indices(10,1);edge=mat[:,idx[0],idx[1]];nn=mat[:,:5,5:].argmin(2)
   total[:,0]+=np.mean(abs(edge[:-1]-edge[-1]),axis=1);total[:,1]+=np.mean(nn[:-1]==nn[-1],axis=1);N+=1
  b=y[j+2].get('ball')
  if b:
   for h,k in enumerate(tags):
    r=v[k][j].get('b');total[h,2]+=int(bool(r) and math.dist(r[:2],b[:2])<=5)
  for h,k in enumerate(tags):
   if 'C' in k or k=='v27':
    old=tracks[tags.index(arm(set('ABCDE' if k=='v27' else k)-{'C'}))][j]
    for n,p in tracks[h][j].items():
     if n in old and n in truth and old[n][1]!=p[1]:
      total[h,3]+=int(math.dist(p[1],truth[n])<=5)-int(math.dist(old[n][1],truth[n])<=5)
total[:,:2]/=N
for i,name in enumerate(['pair_mae','nearest_agreement','ball_explicit_hits','exchange_net']):
 d=dict(zip(tags,total[:,i]))
 for k in 'ABCDE':
  diff=[]
  for order in permutations('ABCDE'):
   t=order[:order.index(k)];diff.append(d[arm(t+(k,))]-d[arm(t)])
  q.append(dict(metric=name,k=k,base=d['fusion'],full=d['v27'],mean=np.mean(diff),low=min(diff),high=max(diff),frames=N if i<2 else ''))
 assert np.isclose(sum(r['mean'] for r in q[-5:]),d['v27']-d['fusion'])
dump('marginal_extra',q);dump('falsify',[dict(mode=k,held=sum(r['held'] for r in res if r['mode']==k),hits=sum(r['hits'] for r in res if r['mode']==k)) for k in sorted(set(a['mode'] for a in res))])
