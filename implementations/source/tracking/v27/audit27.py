from links import *
from evaluate import m
from verify20 import rows
from oracles25 import scores
from scipy.stats import norm
from itertools import permutations
from math import dist
d=read('fixture');pre=json.load(open('results/pre25.json'));o=[];sums=Counter()
for u,l in sorted(d['data'].items()):
 v=json.load(gzip.open('runs/'+u+'.gz'))[0];seq=m(v['v27']);y=l['labels'];sp=[s for s in d['spans'] if s['clip']==u and s['hz']==5]
 def extend(j):
  if j>=0:return seq[j]
  return {n:(seq[0][n][0],p) for n,p in pre[u].get(str(j),{}).items()}
 for lag in [-5,-4,-3,-2,-1,0,1]:
  z=scores(seq,y,sp,lag,0);sums[lag]+=z[0]
 for s in sp:
  for n in s['ids']:
   def test(lag,mode):
    prev=set()
    for h,i in enumerate(s['indices']):
     j=i+lag;truth=y[i]['true'][n];f=extend(j) if mode=='boundary' else seq[j] if 0<=j<len(seq) else {}
     if mode=='first_second' and h<5 or mode=='first' and h==0:continue
     if mode=='first_identity' and h==0:
      if min([dist(p,truth) for k,p in f.values()]+[99])<=5:continue
     if n not in f:return 0
     k,p=f[n]
     if dist(p,truth)>5:return 0
     prev.add(k)
    return int(len(prev)<=1)
   o.append(dict(clip=u,name=n,poss=s['id'],ordinary=test(-2,''),boundary=test(-2,'boundary'),first=test(-2,'first'),first_second=test(-2,'first_second'),first_identity=test(-2,'first_identity'),time_init=max(test(h,'first_second') for h in range(-5,2))))
dump('special',o);print('upper bounds',{k:sum(a[k] for a in o) for k in list(o[0])[3:]},sums)
sc={q['model']:q for q in rows('scores') if q['group']=='All'}
effects=[]
def key(z):return ''.join(c for c in 'ABCDE' if c in z) if 0<len(z)<5 else 'v27' if z else 'fusion'
for metric in ['hits','started','success','rmse','precision_pct']:
 for k in 'ABCDE':
  diff=[]
  for p in permutations('ABCDE'):
   s=p[:p.index(k)];diff.append(float(sc[key(s+(k,))][metric])-float(sc[key(s)][metric]))
  effects.append(dict(metric=metric,k=k,mean=np.mean(diff),low=min(diff),high=max(diff)))
dump('marginal',effects)
print('time',[(k,np.mean([float(r[k]) for r in rows('time25')])) for k in ('nearest','robust')])
print('manual',[(k,np.median([float(r[k]) for r in rows('manual')])) for k in ('prior','corrected')])
