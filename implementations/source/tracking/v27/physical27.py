"""Diagnostic constrained camera fit. Manual points excluded from optimizer."""
from sensors import *
from geometry21 import warp
pri=read('priors');res=[]
for r in csv.DictReader(open('inputs/manual.csv')):
 u=r['clip'];i=int(r['index']);H=np.array(pri[u][i]['H']);G=np.linalg.inv(H)
 # Assume square pixels and fixed principal point on 640x360.
 L=np.array([[1,0,-320],[0,1,-180],[0,0,1]])@G
 a,b=L[:2,0],L[:2,1];x,y=L[2,:2]
 A=np.array([x*y,x*x-y*y]);B=np.array([a@b,a@a-b@b])
 f2=-A@B/max(A@A,1e-25)
 point=np.array([float(r['x']),float(r['y'])])*([640/856,360/480] if u.startswith('00225') else 1)
 k=r['landmark'];gt=np.array([47,25] if k=='center' else [19 if k.startswith('left') else 75,17 if k.endswith('far') else 33])
 prior=math.dist(warp(H,[point])[0],gt);err=None
 if 80**2<f2<5000**2:
  f=np.sqrt(f2);K=np.array([[f,0,320],[0,f,180],[0,0,1]])
  M=np.linalg.solve(K,G);U,s,V=np.linalg.svd(M[:,:2],full_matrices=False)
  R=U@V;T=M[:,2]/s.mean();C=np.linalg.inv(K@np.c_[R,T])
  err=math.dist(warp(C,[point])[0],gt)
 res.append(dict(focal2=f2,prior=prior,constrained=err))
dump('physical27',res)
print(len(res),sum(a['constrained'] is not None for a in res))
