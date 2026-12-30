"""Diagnostic only. Predict optically nearest same-side player from OCR alone."""
from fit23 import *
from scipy.optimize import minimize
D=read('fixture')['data'];C=read('context');cases=[]
for u,r in sorted(sequences().items()):
 tr=tracks(r);ids,toks=data(u)[4:6];L=D[u]['labels']
 for token,(idx,q) in ids.items():
  if len(idx)<3:continue
  n=token[0];i=int(idx[len(idx)//2]);names=sorted(k for k in C[u][i]['line'] if k[0]==n[0])
  if len(names)!=5 or i>=98 or not L[i+2]:continue
  truth=L[i+2]['true']
  if not all(k in truth for k in names):continue
  dist=np.linalg.norm(np.array([truth[k] for k in names])-tr[i][n],axis=1)
  if min(dist)>3 or np.sort(dist)[1]-min(dist)<2:continue
  a=q[:,[digit(k) for k in names]]
  X=np.stack([a[0],a.mean(0),a.max(0),a.std(0),a[-1],(a>.2).mean(0)],1)
  cases.append((u,i,n,fold(u),X,dist.argmin(),names))
X=np.stack([a[4] for a in cases]);y=np.array([a[5] for a in cases]);g=np.array([a[3] for a in cases]);rows=[];ledger=[]
from scipy.special import softmax
for h in range(3):
 fit=g!=h;test=~fit
 def loss(w):
  pred=softmax(X[fit]@w,axis=1)
  return -np.log(pred[np.arange(fit.sum()),y[fit]]+1e-12).sum()+.5*w@w
 w=minimize(loss,np.zeros(6),method='BFGS').x;np.save(f'weights/jersey{h}.npy',w)
 for tag,z in [('single',X[:,:,0]),('pooled',X[:,:,1]),('learned',X@w)]:
  p=softmax(z[test],axis=1);good=(p.argmax(1)==y[test]);eligible=np.ptp(p,axis=1)>1e-7
  rows.append(dict(fold=h,model=tag,train=fit.sum(),n=test.sum(),called=eligible.sum(),correct=(good&eligible).sum(),loss=-np.log(p[np.arange(test.sum()),y[test]]).mean()))
  if tag=='learned':
   for b,j in enumerate(np.flatnonzero(test)):
    u,i,n,_,_,label,names=cases[j];ledger.append([u,i,n,names,int(label),p[b].tolist()])
dump('jersey24',rows);json.dump(ledger,open('results/jersey24.json','w'))
