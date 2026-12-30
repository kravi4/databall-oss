"""Exploratory temporal court refinement. Fit floor grid in normalized image coordinates."""
from features21 import *
from scipy.spatial import ConvexHull
from scipy.sparse import diags,eye,kron
from scipy.sparse.linalg import spsolve
def warp(h,xy):
 a=np.c_[xy,np.ones(len(xy))]@h.T
 if np.any(abs(a[:,2])<1e-8):raise ValueError('horizon')
 return a[:,:2]/a[:,2:]
def dlt(x,y):
 def norm(x):
  c=x.mean(0);s=2**.5/max(1e-10,np.linalg.norm(x-c,axis=1).mean())
  return (x-c)*s,np.array([[s,0,-c[0]*s],[0,s,-c[1]*s],[0,0,1]])
 a,A=norm(x);b,B=norm(y);U=[]
 for (i,j),(k,l) in zip(a,b):
  U.extend([[i,j,1,0,0,0,-k*i,-k*j,-k],[0,0,0,i,j,1,-l*i,-l*j,-l]])
 if np.linalg.matrix_rank(U)<8:raise ValueError('degenerate')
 H=np.linalg.inv(B)@np.linalg.svd(U)[2][-1].reshape(3,3)@A
 return H/H[2,2]
def ransac(x,y):
 rng=np.random.default_rng(21);best=[]
 for _ in range(80):
  ids=rng.choice(len(x),4,replace=False)
  try:H=dlt(x[ids],y[ids]);mask=np.flatnonzero(np.linalg.norm(warp(H,x)-y,axis=1)<2)
  except (ValueError,np.linalg.LinAlgError):continue
  if len(mask)>len(best):best=mask
 if len(best)<4:raise ValueError('no consensus')
 return dlt(x[best],y[best])
def bundle(pr,seg,data,cam):
 # Linearize in grid locations per frame, 9 independent floor probes.
 grid=np.array(list(itertools.product([160,320,480],[110,180,250])))
 n=len(pr);src=np.zeros((n,len(grid),2));delta=src.copy();valid=np.zeros(n)
 for i,r in enumerate(pr):
  if r['H'] is None:continue
  xy=warp(np.array(r['H']),grid)
  if np.max(abs(xy))>175:continue
  src[i]=xy;valid[i]=1
  m=data.get(str(i),{}).get('cam')
  if i and seg[i]==seg[i-1] and valid[i-1] and m and m[1]>20 and m[2]>.45:
   back=warp(np.linalg.inv(m[0]),grid)
   diff=warp(np.array(pr[i-1]['H']),back)-xy
   if np.median(np.linalg.norm(diff,axis=1))<4:delta[i]=diff
 w=np.any(delta[1:],axis=(1,2)).astype(float)
 D=diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n))
 y=delta[1:].reshape(n-1,-1);b=np.tile(cam,(1,len(grid)));x=b.copy()
 for _ in range(5):
  a=w*1.8/np.maximum(1,np.linalg.norm(D@x-y,axis=1)/3)
  x=spsolve(eye(n,format='csc')+D.T@diags(a)@D,b+D.T@(a[:,None]*y))
 H=[]
 for i in range(n):
  if not valid[i]:H.append(None);continue
  H.append(dlt(grid,src[i]+x[i].reshape(-1,2)))
 return H,int(sum(w))
def main():
 pr=read('priors');old=sequences();checks=[];out=[]
 for u,rs in sorted(pr.items()):
  seg=[z['segment'] for z in old[u]]
  cam=np.load('measurements/'+u+'.npy');c=.42*smooth(cam[:,2:4],seg,cam[:,4],1.7)
  path,count=bundle(rs,seg,json.load(open('cache/'+u+'.json'))['data'],c)
  out.append(dict(clip=u,links=count,valid=sum(h is not None for h in path)))
  for row in csv.DictReader(open('inputs/manual.csv')):
   if row['clip']!=u:continue
   i=int(row['index']);land=row['landmark'];p=np.array([[float(row['x']),float(row['y'])]])*([640/856,360/480] if u.startswith('00225') else [1,1])
   target=[47,25] if land=='center' else [19 if land.startswith('left') else 75,17 if land.endswith('far') else 33]
   a=warp(np.array(rs[i]['H']),p)[0]
   checks.append(dict(clip=u,index=i,original=math.dist(a,target),primary=math.dist(a+c[i],target),bundle=math.dist(warp(path[i],p)[0],target) if path[i] is not None else ''))
 dump('camera_links',out);dump('landmarks',checks)
if __name__=='__main__':main()
