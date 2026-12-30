"""Retrospective reference-assisted retrieval only. No inference imports."""
from features21 import *
import torch as t,torch.nn as nn
from scipy.spatial.distance import pdist
t.manual_seed(27);t.set_num_threads(2)
D=read('fixture')['data'];A=[];B=[];G=[];valid=[]
def describe(p):
 if len(p)<4:return np.zeros(10)
 x=np.array(p);return np.r_[x.mean(0)/[94,50],x.std(0)/[47,25],np.quantile(pdist(x),[.1,.3,.5,.7,.9])/50,len(p)/10]
for u,r in sorted(sequences().items()):
 X=np.array([describe(list(q.values())) for q in tracks(r)[:98]])
 Y=np.array([describe(list(q['true'].values()) if q else []) for q in D[u]['labels'][2:]])
 def embed(v):return np.stack([v[2:-2],v[3:-1]-v[1:-3],v[4:]-v[:-4]],axis=1).reshape(-1,30)
 A.append(embed(X));B.append(embed(Y));G.append(fold(u))
 valid.append((X[2:-2,-1]>0)&(Y[2:-2,-1]>0)&np.array([r[i-2]['segment']==r[i+2]['segment'] for i in range(2,96)]))
A,B=t.tensor(np.stack(A)).float(),t.tensor(np.stack(B)).float();mask=t.tensor(np.stack(valid));G=t.tensor(G);out=[];hist=[]
def net():return nn.Sequential(nn.Linear(30,64),nn.GELU(),nn.Linear(64,32))
for k in range(3):
 a=net();b=net();opt=t.optim.AdamW([*a.parameters(),*b.parameters()],lr=.003)
 def similarity(m):
  x=nn.functional.normalize(a(A[m]),dim=-1);y=nn.functional.normalize(b(B[m]),dim=-1)
  return (x@y.transpose(1,2)/.08).masked_fill(~mask[m][:,None,:],-1e5)
 for ep in range(35):
  ix=G!=k;opt.zero_grad();L=similarity(ix);loss=-L.log_softmax(-1).diagonal(dim1=1,dim2=2)[mask[ix]].mean();loss.backward();opt.step()
  hist.append(dict(fold=k,epoch=ep,loss=loss.item()))
 t.save([a.state_dict(),b.state_dict()],'weights/contrast%d.pt'%k)
 with t.no_grad():
  m=G==k;S=similarity(m)
  for tag,L in [('contrast',S),('reverse',S.flip(-1)),('raw',(-t.cdist(A[m,:,:10],B[m,:,:10])).masked_fill(~mask[m][:,None,:],-1e5))]:
   err=(L.argmax(-1)-t.arange(94)).abs()[mask[m]].numpy()
   out.append(dict(fold=k,method=tag,n=len(err),exact=int((err==0).sum()),within400=int((err<=2).sum()),median_ms=np.median(err)*200))
dump('contrast27',out);dump('contrast_train',hist)
