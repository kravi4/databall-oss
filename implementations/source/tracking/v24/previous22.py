"""Offline inference using sealed group-specific heads, without the scoring fixture."""
from features21 import *
from pack import pack
import time

def resolve(tr,seg,f):
 # Two assignment alternatives per team and frame: incumbent vs best appearance-supported swap.
 changes={};alts={}
 for team in 'AH':
  paths=[]
  def trace():
   if not paths:return
   k=int(np.argmin(paths[-1][0]))
   for cost,prev,swap,t in paths[::-1]:
    if k:changes.update({(t,n):v for n,v in swap.items()})
    k=prev[k]
  for i,L in enumerate(tr):
   if i and seg[i]!=seg[i-1]:trace();paths=[]
   ns=[n for n in L if n[0]==team];a=f['identity'][i];conf=f['confidence'][i]
   candidate=max(((sum(conf.get(n,0)*(1 if a.get(n)==v else -1) for n,v in [(h,j),(j,h)]),h,j) for h,j in itertools.combinations(ns,2)),default=(-9,'',''))
   support,h,j=candidate
   swap={h:j,j:h} if support>0 else {}
   if swap:
    for n,v in swap.items():alts[i,n]=v
   cur=[];pointer=[]
   for k,b in enumerate([{},swap]):
    emit=0 if not k else (1.05-1.6*support if b else 1e4)
    if not paths:cur.append(emit);pointer.append(0);continue
    cost,_,prior,_=paths[-1];vals=[]
    for l,p in enumerate([{},prior]):
     shared=set(L)&set(tr[i-1])
     penalty=sum(min(9,(math.dist(tr[i-1][p.get(n,n)],L[b.get(n,n)])/3)**2) for n in shared)
     vals.append(cost[l]+.6*penalty+.8*sum(p.get(n,n)!=b.get(n,n) for n in shared))
    cur.append(min(vals)+emit);pointer.append(int(np.argmin(vals)))
   paths.append((cur,pointer,swap,i))
  trace()
 return changes,alts

def motion(X,seg,observed,lam=.36):
 # Second difference penalty only on fully supported runs within one shot.
 x=X.copy()
 for j in range(X.shape[1]):
  valid=observed[:,j]
  w=(valid[2:]&valid[1:-1]&valid[:-2]&(seg[2:]==seg[1:-1])&(seg[2:]==seg[:-2])).astype(float)
  d=np.diff(X[:,j],axis=0)
  w*=(np.maximum(np.linalg.norm(d[1:],axis=1),np.linalg.norm(d[:-1],axis=1))<7)
  w*=lam
  a=np.pad(w,(0,2));b=np.roll(a,1);c=np.roll(a,2)
  sub=-2*(a+b)
  x[:,j]=solve_banded((2,2),np.stack([c,np.roll(sub,1),1+a+4*b+c,sub,a]),X[:,j])
 return x

