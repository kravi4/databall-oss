from run25 import *
from scipy.special import softmax,expit
def inputs27(u,r):
 old=json.load(gzip.open('archive/'+u+'.gz'));vs=[tracks(z) for z in [r,old['v18'],old['v24'],old['v26']]]
 phase=np.array([a['phase'] for a in old['v26']])
 names=sorted(set(n for s in vs for row in s for n in row))
 P=np.full((100,len(names),4,2),np.nan)
 for h,s in enumerate(vs):
  for i,row in enumerate(s):
   for n,x in row.items():P[i,names.index(n),h]=x
 valid=np.isfinite(P[...,0]);seg=np.array([s['segment'] for s in r]);same=seg[1:]==seg[:-1]
 dist=np.linalg.norm(P[1:]-P[:-1],axis=-1);dist[~same]=np.nan
 speed=np.nan_to_num(dist,nan=10).clip(0,10)
 prev=np.pad(speed,((1,0),(0,0),(0,0)),constant_values=10)
 nxt=np.pad(speed,((0,1),(0,0),(0,0)),constant_values=10)
 dx=np.nan_to_num(np.linalg.norm(P-P[:,:,0:1],axis=-1),nan=10).clip(0,10)
 X=np.stack([np.ones_like(dx),prev/5,nxt/5,dx/5,valid.mean(2,keepdims=True)+0*dx,(prev+nxt<6).astype(float)],-1)
 Q=np.array([1,np.mean(same),np.mean(valid),np.mean(phase)*5,np.std(phase)*5,np.mean(speed<2),np.mean(speed>6),np.mean(np.abs(np.diff(phase)))*5])
 return old,names,P,valid,X,Q,seg
def predfit(W,P,valid,X):
 score=expit(np.einsum('tnkf,kf->tnk',X,W))
 for i in range(1,len(P)):
  score[i]=np.where(valid[i]&valid[i-1],.7*score[i]+.3*score[i-1],score[i])
 return score
