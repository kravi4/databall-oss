from cue23 import *
from run22 import filter_path
import pickle
def assignments(tr,tok,ids,context,horizon):
 maps=[];scores=[]
 for i,row in enumerate(tr):
  mapping={};s={}
  for side in 'HA':
   names=sorted(n for n in row if n[0]==side)
   if len(names)<2:continue
   M=np.zeros((len(names),len(names)))
   for j,n in enumerate(names):
    if tok[i,n] not in ids:continue
    idx,votes=ids[tok[i,n]];q=votes[(idx>=i-horizon*5)&(idx<=i+5)][::3]
    if len(q)<2:continue
    means=q[:,[digit(z) for z in names]].mean(0)
    M[j]=np.sqrt(min(len(q),5))*(means-means[j])
   for j,n in enumerate(names):
    for k,m in enumerate(names):
     if j!=k:M[j,k]-=.85 if m in context[i]['line'] and n in context[i]['line'] else 1e3
   _,a=linear_sum_assignment(-M)
   for j,k in enumerate(a):
    if j!=k:mapping[names[j]]=names[k];s[names[j]]=float(M[j,k])
  assert set(mapping)==set(mapping.values())
  maps.append(mapping);scores.append(s)
 return maps,scores
def apply(u,r,pr,ctx):
 start=time.monotonic();tr=tracks(r)
 with open('derived/'+u+'.pkl','rb') as h:f,g,phase,cam,ids,tok,v,pred=pickle.load(h)
 w=np.load('weights/fold%d.npz'%fold(u));dt,foot,bias,gate=[w[k] for k in ['dt','foot','bias','gate']]
 maps={};output={};fills={}
 for horizon in [0,1,2,5,10,20,30]:
  maps[horizon],confidence=assignments(tr,tok,ids,ctx,horizon)
 for i,n,_,point in pred:
  x,a,b,z=g[i,n]
  p=float(expit(x@gate))
  if p>.8 and n in ctx[i]['line'] and sum(k[0]==n[0] for k in tr[i])<5 and min([math.dist(point,y) for y in tr[i].values()]+[20])>1.25:fills[i,n]=np.clip(point,[0,0],[94,50]).tolist()
 components={}
 for key,(x,d,c) in f.items():
  components[key]=(d+dt*v[key],np.clip(x@foot,-1,1)*.45 if x[3]>.25 or x[-1]>.45 else np.zeros(2),c+bias)
 for timeflag,depth,camera in itertools.product(range(2),repeat=3):
  pos=[]
  for i,l in enumerate(tr):
   row={}
   for n,p in l.items():
    a,b,c=components[i,n];row[n]=np.clip(p+timeflag*a+depth*b+camera*c,[0,0],[94,50]).tolist()
   pos.append(row)
  for horizon in ([-1,30,0,1,2,5,10,20] if timeflag*depth*camera else [-1,30]):
   A=maps.get(horizon,[{} for _ in r]);z=[{A[i].get(n,n):p for n,p in l.items()} for i,l in enumerate(pos)]
   for smooth in ([0,1] if horizon in [-1,30] else [1]):
    tag=''.join(c for c,a in zip('TIDCG',[timeflag,horizon>=0,depth,camera,smooth]) if a)
    if not tag:continue
    if tag=='TIDCG':tag='v23' if horizon==30 else 'prefix%d'%horizon
    y=filter_path(z,r) if smooth else z
    if smooth:
     for (i,n),p in fills.items():
      if n not in y[i] and sum(k[0]==n[0] for k in y[i])<5:y[i][n]=p
    seq=pack(y,r)
    if tag=='v23':
     for i,s in enumerate(seq):
      src={};risk={};vis={}
      for n in y[i]:
       k=(i,n)
       if k not in f:src[n]='bridge';risk[n]=[None,None,float(expit(g[k][0]@gate))];vis[n]='inferred';continue
       x=f[k][0];src[n]='swap' if n in A[i] else 'ankle' if x[-1] else 'mask' if x[3] else 'prior'
       risk[n]=[x[9],x[8],None];vis[n]='proposal' if x[8] else 'unknown'
      s.update(source=src,visibility=vis,risk=risk,phase=float(phase[i]+dt),camera=(cam[i]+bias).tolist(),b=pr[i]['b'],alternative=A[i],swapProb=confidence[i])
    output[tag]=seq
 stats=dict(clip=u,seconds=time.monotonic()-start,swaps=sum(map(len,maps[30])),bridges=len(fills),samples=len(f))
 output.update(json.load(gzip.open('archive/'+u+'.gz')))
 with gzip.open('runs/'+u+'.gz','wt',compresslevel=1) as h:json.dump([output,stats],h,allow_nan=False,separators=(',',':'))
 print(stats,flush=True)
if __name__=='__main__':
 pr=read('priors');ctx=read('context')
 for u,r in sorted(sequences().items()):apply(u,r,pr[u],ctx[u])
