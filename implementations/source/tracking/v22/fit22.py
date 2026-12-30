from cues22 import *
def train():
 base=sequences();pr=read('priors');d=read('fixture')['data'];foot=[];identity=[];gates=[];audit=[];splits=[]
 for u,r in sorted(base.items()):
  tr=tracks(r);lab=d[u]['labels']
  def truth(i,n):return lab[i+2]['true'].get(n) if i<98 and lab[i+2] else None
  feat,pairs,gaps,*_=visual(u,r,pr[u])
  for (i,n),(x,delta,cam) in feat.items():
   y=truth(i,n)
   if y is None:continue
   e=y-tr[i][n]
   if np.linalg.norm(e)<=6 and (x[3]>.25 or x[-1]>.45):foot.append((fold(u),x,e))
  for (i,n,v),x in pairs.items():
   if truth(i,n) is None or truth(i,v) is None:continue
   a,b=tr[i][n],tr[i][v];y,z=truth(i,n),truth(i,v)
   old=sum([math.dist(a,y)<=5,math.dist(b,z)<=5]);new=sum([math.dist(b,y)<=5,math.dist(a,z)<=5])
   identity.append((fold(u),x,int(new>old)))
   audit.append(dict(clip=u,i=i,first=n,second=v,prior=old,alternate=new,reciprocal=x[1],min_vote=x[3],samples=x[5],appearance=x[7]))
  for (i,n),(x,a,b,t) in gaps.items():
   if truth(i,n) is not None:
    point=tr[a][n]*(1-t)+tr[b][n]*t
    gates.append((fold(u),x,int(math.dist(point,truth(i,n))<=5)))
 dump('identity_pairs',audit)
 for k,items in enumerate([foot,identity,gates]):
  folds,x,y=map(np.array,zip(*items))
  for test in range(3):
   tridx=folds!=test;X=x[tridx];Y=y[tridx]
   if k==0:
    w=np.zeros((X.shape[1],2))
    for _ in range(6):
     q=1/np.maximum(1,np.linalg.norm(X@w-Y,axis=1))
     w=np.linalg.solve((X.T*q)@X+np.eye(X.shape[1])*65,(X.T*q)@Y)
    err=np.linalg.norm(x[~tridx]@w-y[~tridx],axis=1);baseline=np.linalg.norm(y[~tridx],axis=1)
   else:
    w=fitlog(X,Y)
    err=(expit(x[~tridx]@w)-y[~tridx])**2;baseline=(Y.mean()-y[~tridx])**2
   np.save(f'weights/f{k}_{test}.npy',w)
   splits.append(dict(head=['foot','swap','gap'][k],group=test,train=len(X),test=len(err),baseline=baseline.mean(),loss=err.mean()))
 dump('training',splits)
if __name__=='__main__':train()
