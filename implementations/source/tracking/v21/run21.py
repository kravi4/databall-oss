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

def process(u,r,pr,ctx):
 start=time.perf_counter()
 w,h,g=[np.load(f'weights/head{j}_{fold(u)}.npy') for j in range(3)]
 tr=tracks(r);seg=np.array([z['segment'] for z in r]);N=sorted(set().union(*tr));ind={n:i for i,n in enumerate(N)}
 feat,gaps,f,shift,cam=extract(u,r,pr)
 sw,alt=resolve(tr,seg,f)
 base=np.zeros((100,len(N),2));mask=np.zeros(base.shape[:2],bool)
 B,C,D=np.zeros((3,*base.shape));risk={}
 for (i,n),(x,b,c,conf,q) in feat.items():
  j=ind[n];base[i,j]=tr[i][n];mask[i,j]=True
  B[i,j]=b;C[i,j]=c;D[i,j]=np.clip(apply(w,x),-.8,.8)*.65 if x[3]>.25 else 0
  risk[i,n]=[float(conf),float(q),float(expit(apply(h,x)))]
 output={};fills={};choices={}
 for key,(x,a,b,t) in gaps.items():
  i,n=key
  score=float(expit(apply(g,x)))
  if score>=.55 and x[2]<1.25 and n in ctx[i]['line'] and not any((l,n) in sw for l in (a,b)):
   choices[i,n]=(a,b,t,score)
 for b,c,d,e in itertools.product([0,1],repeat=4):
  tag=''.join(k for k,x in zip('BCDE',[b,c,d,e]) if x)
  mat=base+b*B+c*C+d*D
  if e:
   for (i,n),dest in sw.items():mat[i,ind[dest]]=base[i,ind[n]]+b*B[i,ind[n]]+c*C[i,ind[n]]+d*D[i,ind[n]]
  for use in [0,1]:
   name=tag+('F' if use else '')
   if not name:continue
   z=motion(mat,seg,mask) if use else mat
   z=np.clip(z,[0,0],[94,50])
   p=[{n:z[i,ind[n]].tolist() for n in sorted(L)} for i,L in enumerate(tr)]
   fill={}
   if use:
    for (i,n),(a,k,t,score) in choices.items():
     y=(z[a,ind[n]]*(1-t)+z[k,ind[n]]*t).tolist()
     if sum(m[0]==n[0] for m in p[i])<5 and all(math.dist(o,y)>1.25 for o in p[i].values()):
      p[i][n]=y;fill[i,n]=score
   seq=pack(p,r)
   if name=='BCDEF':
    name='v21';fills=fill
    for i,L in enumerate(p):
     row=seq[i];row.update(source={},visibility={},risk={},b=pr[i]['b'],camera=cam[i].tolist(),phase=float(shift[i]),alternative={})
     for n in L:
      key=i,sw.get((i,n),n);a=(i,n) in fill
      row['source'][n]='bridge' if a else 'swap' if key in sw else 'contact' if feat[key][0][3]>.25 else 'prior'
      row['visibility'][n]='inferred' if a else 'proposal' if risk[key][1] else 'unknown'
      row['risk'][n]=[None,None,fill[i,n]] if a else risk[key]
      if key in alt:row['alternative'][n]=alt[key]
    output['strict']=pack([{n:y for n,y in L.items() if seq[i]['risk'][n][-1]>=.35} for i,L in enumerate(p)],r)
   output[name]=seq
 stats=dict(clip=u,fold=fold(u),swaps=len(sw),candidates=len(alt),fills=len(fills),gaps=len(gaps),shift_ms=float(np.abs(shift).mean()*1000),seconds=time.perf_counter()-start)
 old=json.load(gzip.open('frozen/runs/'+u+'.gz'))[0]
 for key in ['v18','v19','v20','hold','velocity','linear']:output[key]=old[key]
 with gzip.open('runs/'+u+'.gz','wt',compresslevel=1) as out:json.dump([output,stats],out,separators=(',',':'),allow_nan=False)
 return stats
if __name__=='__main__':
 seq=sequences();pr=read('priors');ctx=read('context')
 for u in sorted(seq):print(process(u,seq[u],pr[u],ctx[u]),flush=True)
