import json,numpy as np,csv
from scipy.optimize import linear_sum_assignment
r=json.load(open('results/native.json'));old=json.load(open('control/native24.json'));b=json.load(open('control/held27.json'));q=[]
assert r['sha']==old['sha']
last=json.load(open('control/native26.json'))
json.load_cache=json.load(open('control/native25.json'))['frames']
for tag,data in [('v24',old),('v25',json.load(open('control/native25.json'))),('v26',last),('v27',r)]:
 F=data['frames'];n=m=h=0
 for i,_,t,l in b:
  assert abs(F[i][2]-t)<1e-6
  if last['frames'][i][4] or json.load_cache[i][4] or old['frames'][i][4] or r['frames'][i][4]:continue
  a=np.array([x[1:5] for x in l if not x[0]]).reshape(-1,1,4);c=np.array([x[1:5] for x in F[i][5].values() if not x[0]]).reshape(1,-1,4)
  I=np.maximum(0,np.minimum(a[:,:,2:],c[:,:,2:])-np.maximum(a[:,:,:2],c[:,:,:2])).prod(2)
  area=lambda p:(p[:,:,2:]-p[:,:,:2]).prod(2)
  U=I/(area(a)+area(c)-I+1e-9);h+=int((U[linear_sum_assignment(-100*(U>=.5)-U)]>=.5).sum());n+=len(a);m+=c.shape[1]
 q.append(dict(tag=tag,frames=len(F),seconds=data['seconds'],direct=sum(s[4] for s in F),ball=sum(any(d[0]==32 for d in s[5].values()) for s in F),n=n,h=h,m=m,f1=2*h/(n+m) if n+m else None))
with open('results/native27.csv','w') as f:
 w=csv.DictWriter(f,q[0]);w.writeheader();w.writerows(q)
