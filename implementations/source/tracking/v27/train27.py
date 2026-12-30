from experts27 import *
from scipy.optimize import minimize
D=read('fixture')['data'];xs=[];ys=[];groups=[];Xq=[];Yq=[];G=[];loss=[]
for u,r in sorted(sequences().items()):
 old,n,P,V,X,q,seg=inputs27(u,r);y=D[u]['labels'];Y=np.full(P.shape[:2]+(2,),np.nan)
 for i,l in enumerate(y[2:]):
  if l:
   for k,p in l['true'].items():
    if k in n:Y[i,n.index(k)]=p
 e=np.linalg.norm(P-Y[:,:,None],axis=-1);xs.append(X.reshape(-1,4,6));ys.append(e.reshape(-1,4));groups.extend([fold(u)]*(100*len(n)))
 # Match within-shot observations against each common training reference.
 ix=np.arange(4,96);err=[]
 for j in range(-4,4):
  good=seg[ix+j]==seg[ix]
  a=P[ix+j,:,0].copy();a[~good]=np.nan
  err.append(np.linalg.norm(a-Y[ix],axis=-1))
 E=np.stack(err,-1);E=E[np.isfinite(E).all(-1)]
 if len(E)>=20:
  Xq.append(q);Yq.append(np.minimum(E,10).mean(0));G.append(fold(u))
x=np.concatenate(xs);y=np.concatenate(ys);groups=np.array(groups);G=np.array(G)
for k in range(3):
 W=[]
 for h in range(4):
  m=(groups!=k)&np.isfinite(y[:,h]);a=x[m,h];b=(y[m,h]<=5).astype(float)
  def fun(w):
   z=a@w
   return np.logaddexp(0,z).sum()-b@z+3*w@w,a.T@(expit(z)-b)+6*w
  fit=minimize(fun,np.zeros(6),jac=True,method='L-BFGS-B');W.append(fit.x);loss.append(dict(fold=k,expert=h,n=len(a),loss=fit.fun/len(a),ok=fit.success))
 m=G!=k;Q=np.array(Xq)[m];L=np.array(Yq)[m];L-=L.mean(1,keepdims=True)
 ridge=np.linalg.solve(Q.T@Q+np.diag([.01]+[2]*7),Q.T@L)
 np.savez('weights/gate%d.npz'%k,W=W,ridge=ridge,train=G[m])
 print(k,len(Q),L.mean(0),flush=True)
dump('fit27',loss)
