"""No reference access. Inputs consist of frozen experts and cached sensor measurements."""
from experts27 import *
def associate(tr,seg,ids,toks,ctx):
 maps=[{} for _ in tr];prob=[{} for _ in tr];log=[]
 for i in range(1,len(tr)-1):
  if seg[i-1]!=seg[i] or seg[i+1]!=seg[i]:continue
  for side in 'HA':
   names=sorted(n for n in tr[i] if n[0]==side and n in ctx[i]['line'] and n in tr[i-1] and n in tr[i+1])
   if len(names)<2:continue
   z=np.array([tr[i][n] for n in names]);m=np.array([(tr[i-1][n]+tr[i+1][n])/2 for n in names])
   if np.linalg.norm(m-z,axis=1).max()<3:continue
   N=len(names);cost=cdist(m,z)+1.5*(1-np.eye(N))
   for j,n in enumerate(names):
    item=ids.get(toks.get((i,n)))
    if item is not None:
     ix,v=item;use=np.flatnonzero(abs(ix-i)<=12)[::3]
     if len(use):cost[:,j]-=1.3*v[use][:,[digit(a) for a in names]].mean(0)
   D=np.c_[cost,np.full((N,N),7.)]
   rows,cols=linear_sum_assignment(D);q=softmax(-D,1)
   accept=bool(max(cols)<N and any(cols!=rows) and all(q[j,k]>.7 and math.dist(z[k],m[j])<3 for j,k in enumerate(cols) if j!=k))
   log.append([i,names,cols.tolist(),q.tolist(),accept])
   for j,k in enumerate(cols):
    prob[i][names[j]]=float(1-q[j,j])
    if j!=k and accept:maps[i][names[k]]=names[j]
 return maps,prob,log
def infer(u,r,pr,ctx,flight):
 start=time.monotonic();old,names,P,V,X,Q,seg=inputs27(u,r)
 w=np.load('weights/gate%d.npz'%fold(u));assert fold(u) not in w['train']
 f,g,phase,cam,ids,toks,vel,pred=pickle.load(open('derived/'+u+'.pkl','rb'))
 conf=predfit(w['W'],P,V,X);logits=np.where(V,conf*12,-100)
 weights=softmax(logits,axis=-1);mix=(np.nan_to_num(P)*weights[...,None]).sum(2)
 # Do not interpolate distant competing modes.
 hi=logits.argmax(-1);best=np.take_along_axis(P,hi[:,:,None,None],axis=2)[:,:,0]
 bad=(np.linalg.norm(P-best[:,:,None],axis=-1)>4).any(2);mix[bad]=best[bad]
 pri=tracks(r);base=[{n:mix[i,j] for j,n in enumerate(names) if V[i,j,0]} for i in range(100)]
 lags=np.arange(-4,4);lagp=softmax(-(Q@w['ridge'])/.065);offset=float(lagp@lags)
 delta=np.zeros_like(mix)
 for j,p in zip(lags,lagp):
  k=np.clip(np.arange(100)+j,0,99)
  ok=(seg[k]==seg)[:,None]&V[k,:,0]&V[:,:,0]
  diff=mix[k]-mix;ok&=np.linalg.norm(diff,axis=2)<6
  delta+=np.where(ok[...,None],diff*p,0)
 # B uses same-segment robust multipoint projection residuals, gated ankle residual.
 corrections=[];geo=np.zeros((100,2))
 for i,s in enumerate(r):
  if pr[i]['H'] is None or np.linalg.cond(pr[i]['H'])>1e6:continue
  terms=[f[j,n][2] for j in range(max(0,i-1),min(100,i+2)) if seg[i]==seg[j] for n in pri[j]]
  if terms:geo[i]=np.clip(np.median(terms,0),-1,1)
 bcor=np.zeros_like(mix)
 for i,row in enumerate(base):
  for n in row:
   x=f[i,n][0];j=names.index(n)
   bcor[i,j]=.45*(geo[i]-old['v26'][i]['camera'])+.25*np.clip(x[-3:-1],-1,1)*x[-1]
 # D includes high-recall historical candidates and fresh same-shot bridges.
 adds=entries(base,r,ctx)
 for i,row in enumerate(base):
  for j,n in enumerate(names):
   if n in row or not V[i,j,1] or n not in ctx[i]['line'] or conf[i,j,1]<.28:continue
   if not any(0<=k<100 and seg[k]==seg[i] and n in base[k] and math.dist(base[k][n],P[i,j,1])<5 for k in [i-1,i+1]):continue
   if sum(k[0]==n[0] for k in row)+sum(h==i and a[0]==n[0] for h,a in adds)<5:adds.setdefault((i,n),P[i,j,1])
 b=ball(pr,r);mode=[]
 for i,z in enumerate(b):
  if z and (u,i) in flight and math.dist(z[:2],flight[u,i])<5:
   b[i]=flight[u,i];mode.append('flight')
  elif z and not pr[i]['b']:mode.append('interpolated')
  elif z:mode.append('near_player' if min([math.dist(z[:2],q) for q in base[i].values()]+[99])<4 else 'free')
  else:mode.append('absent')
 out=old;logs={}
 for A,B in itertools.product(range(2),repeat=2):
  pts=np.clip(mix+A*delta+B*bcor,[0,0],[94,50])
  tr=[{n:pts[i,names.index(n)] for n in row} for i,row in enumerate(base)]
  maps,prob,logs[str(A)+str(B)]=associate(tr,seg,ids,toks,ctx)
  for C,D in itertools.product(range(2),repeat=2):
   track=[]
   for i,row in enumerate(tr):
    z={maps[i].get(n,n) if C else n:q.tolist() for n,q in row.items()}
    if D:
     for n in ctx[i]['line']:
      if (i,n) in adds and len(z)<10:z[n]=adds[i,n].tolist()
    track.append(z)
   seq=pack(track,r)
   tag=''.join(k for k,a in zip('ABCD',[A,B,C,D]) if a)
   out[tag or 'fusion']=seq
   seq=[dict(s,b=b[i]) for i,s in enumerate(seq)]
   if tag=='ABCD':
    for i,s in enumerate(seq):
     src={};risk={};vis={}
     for n in track[i]:
      k=maps[i].get(n,n);real=n in base[i]
      src[n]='swap' if n in maps[i] else 'fusion' if real else 'anonymous'
      vis[n]='unknown' if real else 'proposal';risk[n]=[float(conf[i,names.index(n)].max()) if real else 0.,float(not real),None]
     s.update(source=src,risk=risk,visibility=vis,phase=offset/5,camera=geo[i].tolist(),alternative=maps[i],swapProb=prob[i],regime=mode[i])
   out['v27' if tag=='ABCD' else tag+'E']=seq
 for k,arr in [('mean27',np.nan_to_num(P).sum(2)/V.sum(2).clip(1)[...,None]),('median27',np.ma.median(np.ma.masked_invalid(P),axis=2).filled(0)),('select27',best)]:
  out[k]=pack([{n:arr[i,names.index(n)].tolist() for n in row} for i,row in enumerate(base)],r)
 stats=dict(clip=u,seconds=time.monotonic()-start,swaps=sum(map(len,maps)),bridges=len(adds),samples=len(f))
 with gzip.open('runs/'+u+'.gz','wt',compresslevel=1) as h:json.dump([out,stats],h,allow_nan=False,separators=(',',':'))
 np.savez_compressed('experiments/'+u+'.npz',weights=weights,valid=V,names=names,lag=lagp,hyp=json.dumps(logs))
 print(stats,flush=True)
if __name__=='__main__':
 pr=read('priors');ctx=read('context')
 flight={(a['clip'],int(a['i'])):[float(a['x']),float(a['y'])] for a in csv.DictReader(open('results/flight25.csv')) if int(a['accepted'])}
 for u,r in sorted(sequences().items()):infer(u,r,pr[u],ctx[u],flight)
