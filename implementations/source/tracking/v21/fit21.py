"""Cross-fit on the other two broadcast groups. No selection on scored spans."""
from features21 import *
def fit():
 pr=read('priors');seq=sequences();lab=read('fixture')['data'];rows=[];groups=[[],[],[]]
 for u,r in sorted(seq.items()):
  tr=tracks(r);L=lab[u]['labels']
  obs,missing,*_=extract(u,r,pr[u])
  def truth(i,n):
   if i+2<len(L) and L[i+2]:return L[i+2]['true'].get(n)
  for (i,n),(x,*_) in obs.items():
   y=truth(i,n)
   if y is None:continue
   diff=y-tr[i][n];dist=np.linalg.norm(diff)
   groups[1].append((fold(u),x,float(dist<=5)))
   if dist<=4 and x[3]>0:groups[0].append((fold(u),x,diff))
  for (i,n),(x,a,b,t) in missing.items():
   y=truth(i,n)
   if y is None:continue
   pos=tr[a][n]*(1-t)+tr[b][n]*t
   groups[2].append((fold(u),x,float(math.dist(pos,y)<=5)))
 for j,g in enumerate(groups):
  h,x,y=map(np.array,zip(*g))
  for k in range(3):
   train=h!=k;X=x[train];Y=y[train];assert set(h[train])==set(range(3))-{k}
   if j==0:
    w=np.zeros((X.shape[1],2))
    for _ in range(5):
     a=1/np.maximum(1,np.linalg.norm(X@w-Y,axis=1))
     w=np.linalg.solve((X.T*a)@X+np.eye(X.shape[1])*30,(X.T*a)@Y)
    err=np.linalg.norm(x[~train]@w-y[~train],axis=1).mean();prior=np.linalg.norm(y[~train],axis=1).mean()
   else:
    w=fitlog(X,Y);err=np.mean((expit(x[~train]@w)-y[~train])**2);prior=np.mean((Y.mean()-y[~train])**2)
   np.save(f'weights/head{j}_{k}.npy',w)
   rows.append(dict(head=['local_ft','hit_brier','gap_brier'][j],test_group=k,train=len(Y),test=sum(~train),loss=err,base=prior))
 dump('training',rows)
if __name__=='__main__':fit()
