from graph26 import *
from scipy.special import softmax
def camera(f,r,cam,bias,pr):
 # Shared frame translation constrained by the bundle's per-player projections.
 base=th.tensor(np.array(cam)+bias,dtype=th.float64)
 ix=th.tensor([i for i,n in f]);goal=th.tensor(np.array([c for x,d,c in f.values()]))
 links=th.tensor([s['segment']==q['segment'] for s,q in zip(r,r[1:])])
 w=base.contiguous().clone().requires_grad_();opt=th.optim.LBFGS([w],max_iter=12)
 def fun():
  opt.zero_grad()
  loss=((1+(w[ix]-goal)**2).sqrt()-1).sum()+2*(w-base).square().sum()+3*th.diff(w,dim=0)[links].square().sum()
  loss.backward();return loss
 opt.step(fun)
 return np.array([np.clip(a,-1,1) if h['H'] is not None and np.linalg.cond(h['H'])<1e6 else np.zeros(2) for a,h in zip(w.detach().numpy(),pr)])
def assign(t,r,conf,ctx):
 maps=[{} for _ in t];post=[{} for _ in t];hyp=[]
 for side in 'HA':
  def key(i):return r[i]['segment'],tuple(sorted(n for n in t[i] if n[0]==side and n in ctx[i]['line']))
  for (_,names),group in itertools.groupby(range(len(t)),key):
   I=list(group);N=len(names)
   if N<2 or len(I)<3:continue
   states=[{}]+[{a:b,b:a} for a,b in itertools.combinations(names,2)]
   pos=np.array([[t[i][n] for n in names] for i in I])
   perm=np.array([[names.index(s.get(n,n)) for n in names] for s in states])
   pts=pos[:,perm,:]
   trans=np.minimum(9,np.linalg.norm(pts[1:,None]-pts[:-1,:,None],axis=-1)).sum(-1)
   trans+=3*(1-np.eye(len(states)))
   cost=np.array([[sum(.25+conf[i][n] for n in s) for s in states] for i in I])
   cost[[0,-1],1:]=1e5
   fw=[cost[0]];back=[]
   for j,a in enumerate(trans):
    z=fw[-1][:,None]+a;fw.append(z.min(0)+cost[j+1]);back.append(z.argmin(0))
   tail=np.zeros(len(states));k=0
   for j in reversed(range(len(I))):
    i=I[j];q=softmax(-(fw[j]+tail)/2)
    hyp.append([i,side,names,k,q.tolist()])
    if k and q[k]>.9:maps[i].update(states[k])
    for n in names:post[i][n]=float(sum(w for w,s in zip(q,states) if n in s))
    if j:tail=(trans[j-1]+cost[j]+tail).min(1);k=int(back[j-1][k])
 return maps,post,hyp
def apply26(u,r,pr,ctx):
 start=time.monotonic();t=tracks(r);f,g,phase,cam,ids,tok,v,pred=pickle.load(open('derived/'+u+'.pkl','rb'))
 net=Graph();net.load_state_dict(th.load(f'weights/g26_{fold(u)}.pt'));net.eval()
 X,M,Z=build(u,r);M[:,0]=False
 with th.no_grad():
  a,d,c,h=net(*tensors(X,M)).unbind(-1)
  a=.3*a.sigmoid().numpy();d=.12*d.tanh().numpy();c=c.sigmoid().numpy()
 conf=[{n:float(c[i,j]) for j,n in enumerate(row)} for i,row in enumerate(t)]
 maps,post,hyp=assign(t,r,conf,ctx)
 w=np.load('weights/fold%d.npz'%fold(u));geom=camera(f,r,cam,w['bias'],pr)
 adds=entries(t,r,ctx);b=ball(pr,r);off=[];rows=[]
 for i,row in enumerate(t):
  off.append(float(np.median(d[i,:len(row)])) if row else 0.)
  z={}
  for j,(n,p) in enumerate(row.items()):
   x=f[i,n][0]
   foot=.45*np.clip(x@w['foot'],-1,1) if pr[i]['H'] is not None and (x[3]>.25 or x[-1]>.45) else np.zeros(2)
   z[n]=(p,np.clip(a[i,j]*Z[i,j,0],-1,1),off[i]*Z[i,j,1],foot)
  rows.append(z)
 out=json.load(gzip.open('archive/'+u+'.gz'))
 for A,B,C,D,E in itertools.product(range(2),repeat=5):
  tag=''.join(k for k,on in zip('ABCDE',[A,B,C,D,E]) if on)
  if not tag:continue
  tr=[]
  for i,z in enumerate(rows):
   row={maps[i].get(n,n) if C else n:np.clip(p+A*s+B*d0+D*geom[i]+E*foot,[0,0],[94,50]).tolist() for n,(p,s,d0,foot) in z.items()}
   if E:
    for n in ctx[i]['line']:
     if (i,n) in adds:row[n]=adds[i,n].tolist()
   tr.append(row)
  seq=pack(tr,r)
  if E:
   for i,s in enumerate(seq):s['b']=b[i]
  if tag=='ABCDE':
   for i,s in enumerate(seq):
    src={};risk={};vis={}
    for n in tr[i]:
     k=(i,maps[i].get(n,n))
     if k not in f:src[n]='anonymous';risk[n]=[0.,1.,None];vis[n]='proposal';continue
     x=f[k][0];src[n]='swap' if n in maps[i] else 'ankle' if x[-1] else 'mask' if x[3] else 'prior'
     risk[n]=[x[9],x[8],None];vis[n]='proposal' if x[8] else 'unknown'
    s.update(source=src,visibility=vis,risk=risk,phase=off[i],camera=geom[i].tolist(),alternative=maps[i],swapProb=post[i])
   tag='v26'
  out[tag]=seq
 stats=dict(clip=u,seconds=time.monotonic()-start,swaps=sum(map(len,maps)),bridges=len(adds),samples=len(f))
 with gzip.open('runs/'+u+'.gz','wt',compresslevel=1) as h:json.dump([out,stats],h,allow_nan=False,separators=(',',':'))
 np.savez_compressed('experiments/'+u+'.npz',X=X,Z=Z,a=a,d=d,c=c,H=json.dumps(hyp))
 print(stats,flush=True)
if __name__=='__main__':
 pr=read('priors');ctx=read('context')
 for u,r in sorted(sequences().items()):apply26(u,r,pr[u],ctx[u])
