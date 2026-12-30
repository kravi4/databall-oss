from oracles27 import *
from collections import Counter
D=read('fixture');out=[];cal=[];ball=[];flags=Counter()
flight={(r['clip'],int(r['i'])):r for r in csv.DictReader(open('results/flight25.csv')) if int(r['accepted'])}
for u,dat in sorted(D['data'].items()):
 v=json.load(gzip.open('runs/'+u+'.gz'))[0];a=m(v['v27']);y=dat['labels'];sp=[s for s in D['spans'] if s['clip']==u and s['hz']==5]
 for j,row in enumerate(v['v27'][:98]):
  l=y[j+2];b=row['b'];mode='planar'
  if (u,j) in flight:
   f=flight[u,j];b=[float(f['x']),float(f['y'])];mode='flight'
  if l and l.get('ball'):ball.append(dict(mode=mode,issued=int(bool(b)),hit=int(bool(b) and math.dist(b[:2],l['ball'][:2])<=5)))
 if not sp:continue
 for lag in range(-7,4):
  runs={k:[] for k in ['translation','relative','similarity','reflection','full']}
  for i,l in enumerate(y):
   row=a[i+lag] if l and 0<=i+lag<len(a) else {};truth=l['true'] if l else {};names=sorted(set(row)&set(truth))
   runs['full'].append({n:(n,p) for n,p in truth.items()})
   if not names:
    for k in list(runs)[:-1]:runs[k].append({})
    continue
   X=np.array([row[n][1] for n in names]);Y=np.array([truth[n] for n in names]);x=X-X.mean(0);z=Y-Y.mean(0)
   U,S,V=np.linalg.svd(x.T@z);R=U@V
   if np.linalg.det(R)<0:U[:,-1]*=-1;R=U@V
   scale=max(0,(x@R*z).sum()/max(1e-8,(x*x).sum()))
   for k,p in [('translation',x+Y.mean(0)),('relative',z+X.mean(0)),('similarity',scale*x@R+Y.mean(0)),('reflection',np.array([94,50])-X)]:
    runs[k].append({n:(row[n][0],q) for n,q in zip(names,p)})
  for k,r in runs.items():
   for ident in ([0,2] if k=='similarity' else [0]):
    z=scores(r,y,sp,0,ident);out.append(dict(clip=u,mode=k+('_id' if ident else ''),lag=lag,held=z[0],hits=z[1]))
dump('privileged27',out);dump('switch27',ball)
for k in sorted(set(r['mode'] for r in out)):
 print(k,sum(a['held'] for a in out if a['mode']==k and a['lag']==-2),sum(max(a['held'] for a in out if a['mode']==k and a['clip']==u) for u in set(a['clip'] for a in out)))
print('switched excluding left boundary',len(ball),sum(r['hit'] for r in ball))
