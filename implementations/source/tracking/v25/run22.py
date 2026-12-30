from cues22 import *
from graph22 import Graph,inputs,torch
from follow21 import F,Q
from functools import lru_cache
@lru_cache(None)
def kernel(n):
 # RTS is linear for fixed measurement variance. Propagate all unit impulses at once.
 X=np.eye(n);x=np.stack([X[0],np.zeros(n)]);P=np.diag([2.,100.]);xs=[x];ps=[P]
 for y in X[1:]:
  x=F@x;P=F@P@F.T+Q;gain=P[:,0]/(P[0,0]+2)
  x=x+np.outer(gain,y-x[0]);P=P-np.outer(gain,P[0]);ps.append(P);xs.append(x)
 for i in reversed(range(n-1)):
  k=np.linalg.solve(F@ps[i]@F.T+Q,F@ps[i]).T
  xs[i]=xs[i]+k@(xs[i+1]-F@xs[i])
 return np.array(xs)[:,0]
def filter_path(L,r):
 paths=defaultdict(list)
 for i,a in enumerate(pack(L,r)):
  for n,k,x,y in a['p']:paths[n,k].append((i,[x,y]))
 z=[{} for _ in L]
 for (n,k),path in paths.items():
  ix,x=zip(*path)
  for i,y in zip(ix,np.clip(kernel(len(x))@x,[0,0],[94,50])):z[i][n]=y.tolist()
 return z
def propose(tr,ctx,r,gaps,w,net):
 output={};audit=[]
 for (i,n),(x,a,b,t) in gaps.items():
  if a<2 or b+2>=len(tr) or any(r[k]['segment']!=r[a]['segment'] for k in range(a-2,b+3)) or n not in tr[a-2] or n not in tr[b+2]:continue
  other=sorted(set(tr[a])&set(tr[b])-{n})
  z,line=inputs(tr[a][n],tr[b][n],(tr[a][n]-tr[a-2][n])/.4,(tr[b+2][n]-tr[b][n])/.4,(b-a)/5,t,np.array([tr[a][m] for m in other]),np.array([tr[b][m] for m in other]),[m[0]==n[0] for m in other])
  with torch.no_grad():
   mu,s,p=net(torch.tensor(z[None]));pred=line+(p.exp()[:,:,None]*mu).sum(1)[0].numpy()
  prob=float(expit(x@w))
  audit.append((i,n,prob,pred.tolist()))
  if prob<.4 or x[2]>1.25 or n not in ctx[i]['line'] or sum(k[0]==n[0] for k in tr[i])>=5:continue
  if min([math.dist(pred,pos) for pos in tr[i].values()]+[10])>1.25:output[i,n]=(np.clip(pred,[0,0],[94,50]).tolist(),prob)
 return output,audit
def process(u,r,pr,ctx,net):
 start=time.time();tr=tracks(r);feat,pairs,gaps,phase,cam,links=visual(u,r,pr)
 w,h,g=[np.load(f'weights/f{j}_{fold(u)}.npy') for j in range(3)]
 guard={};alt={};probs={}
 for (i,n,v),x in pairs.items():
  score=float(expit(x@h));alt[i,n]=v;alt[i,v]=n;probs[i,n]=probs[i,v]=score
  if score>.95 and x[1] and x[3]>0 and x[5]>=math.log(4):guard[i,n]=v;guard[i,v]=n
 fill,audit=propose(tr,ctx,r,gaps,g,net)
 out={};ground={k:np.clip(x@w,-1,1)*.45 if x[3]>.25 or x[-1]>.45 else np.zeros(2) for k,(x,_,__) in feat.items()}
 for c,d,e in itertools.product([0,1],repeat=3):
  pos=[{n:np.clip(y+c*feat[i,n][1]+d*ground[i,n]+e*feat[i,n][2],[0,0],[94,50]).tolist() for n,y in t.items()} for i,t in enumerate(tr)]
  for f in (0,1):
   a=[{(guard.get((i,n),n) if f else n):y for n,y in l.items()} for i,l in enumerate(pos)]
   for motion in (0,1):
    tag=''.join(k for k,b in zip('CDEFG',[c,d,e,f,motion]) if b)
    if not tag:continue
    z=filter_path(a,r) if motion else a
    if motion:
     for (i,n),(p,_) in fill.items():
      if sum(t[0]==n[0] for t in z[i])<5:z[i][n]=p
    seq=pack(z,r)
    if tag=='CDEFG':
     tag='v22'
     for i,t in enumerate(seq):
      t.update(b=pr[i]['b'],camera=cam[i].tolist(),phase=float(phase[i]),risk={},visibility={},alternative={},source={},swapProb={})
      for n in z[i]:
       if (i,n) in alt:t['alternative'][n]=alt[i,n];t['swapProb'][n]=probs[i,n]
       if (i,n) in fill:
        t['source'][n]='bridge';t['visibility'][n]='inferred';t['risk'][n]=[None,None,fill[i,n][1]]
       else:
        x=feat[i,n][0];t['risk'][n]=[x[9],x[8],None];t['visibility'][n]='proposal' if x[8] else 'unknown'
        t['source'][n]='swap' if (i,n) in guard else 'ankle' if x[-1] else 'mask' if x[3] else 'prior'
     out['strict']=pack([{n:y for n,y in l.items() if (i,n) in feat and feat[i,n][0][8]>.2} for i,l in enumerate(z)],r)
    out[tag]=seq
 old=json.load(gzip.open('frozen/runs/'+u+'.gz'))[0]
 for k in ['v18','v19','v20','v21','BCF','hold','velocity','linear']:out[k]=old[k]
 out['BCRTS']=json.load(gzip.open('frozen/follow/'+u+'.gz'))['BCRTS']
 stats=dict(clip=u,swaps=len(guard),pairs=len(pairs),gaps=len(gaps),predicted=len(audit),fills=len(fill),links=links,seconds=time.time()-start)
 with gzip.open('runs/'+u+'.gz','wt',compresslevel=1) as f:json.dump([out,stats],f,separators=(',',':'),allow_nan=False)
 return stats
if __name__=='__main__':
 net=Graph();net.load_state_dict(torch.load('weights/graph1.pt',weights_only=True));net.eval()
 base=sequences();pr=read('priors');ctx=read('context')
 for u,r in sorted(base.items()):print(process(u,r,pr[u],ctx[u],net),flush=True)
