from run25 import *
from verify20 import rows
from scipy.special import expit
d=read('fixture');pre=json.load(open('results/pre25.json'));N=H=G=0;flight=[];log=[];resid=[]
for u,r in sorted(d['data'].items()):
 for i,y in enumerate(r['labels'][:2]):
  if not y:continue
  p=pre[u].get(str(i-2),{})
  N+=len(y['true']);H+=len(p);G+=sum(n in p and math.dist(pt,p[n])<=5 for n,pt in y['true'].items())
 seq=json.load(gzip.open('runs/'+u+'.gz'))[0]['v26']
 for j,row in enumerate(seq[:98]):
  lab=r['labels'][j+2]
  if not lab:continue
  for n,token,x,y in row['p']:
   if n not in lab['true']:continue
   delta=np.array([x,y])-lab['true'][n]
   if row['source'][n]=='anonymous':log.append(dict(clip=u,i=j,name=n,error=np.linalg.norm(delta)))
   resid.append(delta)
for a in rows('flight25'):
 j=int(a['i']);u=a['clip']
 if j>=98:continue
 y=d['data'][u]['labels'][j+2]
 if y and y.get('ball'):
  flight.append(dict(accepted=int(a['accepted']),error=math.dist([float(a[k]) for k in ('x','y')],y['ball'][:2]),sd=float(a['sd_z'])))
dump('flight_test',flight);dump('entries',log)
assert N==1210
print('boundary',N,H,G,'entry',len(log))
for h in [1,2,3,5,8,10,15,20,30]:
 t=[r for r in rows('context25') if int(r['requested'])==h];print(h,sum(float(a['connected'])==h for a in t),sum(int(a['named']) for a in t))
for k in (0,1):
 q=[a for a in flight if a['accepted']>=k];print('flight',len(q),sum(a['error']<=5 for a in q))
C=rows('camera25');print('camera',len(C),len(set(a['j'] for a in C)),[np.median([float(a[k]) for a in C]) for k in ['static','flow']])
rng=np.random.default_rng(25);resid=np.array(resid);g,x,y,j,k=zip(*json.load(open('audit/screens.json')));x=np.array(x)[np.arange(len(g)),j];y=np.array(y);k=np.array(k)
o=[]
for mode in ['clean','common','iid','empirical','swap','missing']:
 vals=[]
 for i in range(100):
  a=y-x[:,None]
  if mode=='common':
   e=rng.normal(0,5,x.shape)[:,None];a=y+e-(x[:,None]+e)
  if mode=='iid':a+=rng.normal(0,2,y.shape)-rng.normal(0,2,x.shape)[:,None]
  if mode=='empirical':a+=resid[rng.integers(len(resid),size=y.shape[:2])]-resid[rng.integers(len(resid),size=len(x))][:,None]
  if mode=='swap':
   mask=rng.random(len(g))<.1;a[mask,:2]=a[mask,1::-1]
  if mode=='missing':a[rng.random(y.shape[:2])<.1]=1e6
  vals.append((a*a).sum(2).argmin(1)==k)
 v=np.mean(vals,0);b=np.array([v[np.array(g)==s].mean() for s in sorted(set(g))]);l,h=np.quantile(rng.choice(b,(10000,len(b))).mean(1),[.025,.975])
 o.append(dict(condition=mode,event=v.mean(),game=b.mean(),low=l,high=h))
dump('screen26',o)
