"""Exploratory continuous Kalman filtering and RTS smoothing, no truth or possession resets."""
from features21 import *
from pack import pack
dt=.2
F=np.array([[1,dt],[0,1]])
Q=48*np.array([[dt**3/3,dt**2/2],[dt**2/2,dt]])
def rts(obs):
 x=np.array([obs[0],np.zeros(2)]);P=np.diag([2.,100.]);xf=[x];pf=[P]
 for a in obs[1:]:
  x=F@x;P=F@P@F.T+Q
  k=P[:,0]/(P[0,0]+2)
  x=x+np.outer(k,a-x[0]);P=P-np.outer(k,P[0])
  xf.append(x);pf.append(P)
 sm=xf.copy();cov=pf.copy()
 for i in range(len(xf)-2,-1,-1):
  pred=F@pf[i]@F.T+Q
  G=np.linalg.solve(pred,F@pf[i]).T
  sm[i]=xf[i]+G@(sm[i+1]-F@xf[i])
  cov[i]=pf[i]+G@(cov[i+1]-pred)@G.T
 return np.array(xf)[:,0],np.array(sm)[:,0],np.array(cov)
def follow(u):
 v=json.load(gzip.open('runs/'+u+'.gz'))[0]
 out={}
 for model in ['BC','v21']:
  seq=v[model];paths=defaultdict(list);results=[[{} for _ in seq] for _ in range(2)]
  for i,r in enumerate(seq):
   for n,k,x,y in r['p']:paths[n,k].append((i,[x,y]))
  for (n,k),ps in paths.items():
   t,x=zip(*ps);assert len(t)==1 or np.all(np.diff(t)==1)
   for idx,y in enumerate(rts(x)[:2]):
    for i,z in zip(t,np.clip(y,[0,0],[94,50])):results[idx][i][n]=z.tolist()
  for tag,r in zip(['KF','RTS'],results):out[model+tag]=pack(r,seq)
 with gzip.open('follow/'+u+'.gz','wt') as f:json.dump(out,f)
if __name__=='__main__':
 Path('follow').mkdir(exist_ok=True)
 for p in sorted(Path('runs').glob('*.gz')):follow(p.stem)
