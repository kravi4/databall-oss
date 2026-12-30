from cue23 import *
import pickle
def entries(t,r,ctx,H=30):
 out={}
 for i,row in enumerate(t):
  for side in 'HA':
   miss=sorted(n for n in ctx[i]['line'] if n.startswith(side) and n not in row)
   det=[(np.array([x,y]),p) for team,k,x,y,p in ctx[i]['anon'] if team==side and p>.65 and 0<=x<=94 and 0<=y<=50 and min([math.dist([x,y],v) for v in row.values()]+[8])>1.5]
   if not miss or not det or len(row)>=10:continue
   M=np.full((len(miss),len(det)),99.)
   for j,n in enumerate(miss):
    anchors=[]
    for sign in [-1,1]:
     for dist in range(1,(min(5,H*5) if sign<0 else 5)+1):
      k=i+dist*sign
      if k<0 or k>=len(t) or r[k]['segment']!=r[i]['segment'] or n not in ctx[k]['line']:break
      if n in t[k]:anchors.append((t[k][n],dist));break
    if not anchors:continue
    for l,(p,c) in enumerate(det):
     M[j,l]=max(math.dist(p,q)/(1.6+1.55*d) for q,d in anchors)+.3*(1-c)
   for j,l in zip(*linear_sum_assignment(M)):
    n=miss[j]
    if M[j,l]<1 and min(np.delete(M[:,l],j),default=99)>M[j,l]+.25 and sum(m.startswith(side) for m in row)+sum(k==i and m.startswith(side) for k,m in out)<5:
     out[i,n]=det[l][0]
 return out
def swaps(t,r,ctx):
 # Optimize bounded reciprocal track swaps with two independent boundary anchors.
 maps=[{} for a in t];cost=[{} for a in t];choices=[]
 for i in range(1,len(t)-1):
  for n,m in itertools.combinations(sorted(set(t[i])&set(t[i-1])),2):
   if n[0]!=m[0] or math.dist(t[i][n],t[i-1][n])<6:continue
   def gain(a,b):
    d=lambda u,v:math.dist(t[a][u],t[b][v])
    return d(n,n)+d(m,m)-d(n,m)-d(m,n) if max(d(n,m),d(m,n))<4 else -99
   g=gain(i-1,i)
   if g<7:continue
   for j in range(i+1,min(i+16,len(t))):
    if not {n,m}<=t[j].keys() or any(r[k]['segment']!=r[i]['segment'] or not {n,m}<=set(ctx[k]['line']) for k in range(i-1,j+1)):break
    h=gain(j-1,j)
    if h>7:choices.append((g+h-.25*(j-i),i,j,n,m))
 for score,i,j,n,m in sorted(choices,reverse=True):
  if any({n,m}&maps[k].keys() for k in range(i-1,j+1)):continue
  for k in range(i,j):maps[k].update({n:m,m:n});cost[k].update({n:score,m:score})
 return maps,cost
def ball(pr,r):
 b=[a['b'] for a in pr];out=b[:]
 for i,p in enumerate(b):
  if p:continue
  l=next((j for j in range(i-1,max(-1,i-6),-1) if b[j]),None);h=next((j for j in range(i+1,min(len(b),i+6)) if b[j]),None)
  if l is None or h is None or h-l>5 or len(set(a['segment'] for a in r[l:h+1]))!=1:continue
  x=np.array(b[l][:2]);y=np.array(b[h][:2])
  if math.dist(x,y)<=(h-l)*10:out[i]=(x+(y-x)*(i-l)/(h-l)).tolist()
 return out
def apply(u,r,pr,ctx):
 start=time.monotonic();t=tracks(r);f,g,phase,cam,ids,tok,v,pred=pickle.load(open('derived/'+u+'.pkl','rb'))
 w=np.load('weights/fold%d.npz'%fold(u));dt,foot,bias=[w[k] for k in ['dt','foot','bias']]
 adds=entries(t,r,ctx);maps,cost=swaps(t,r,ctx);b=ball(pr,r);out=json.load(gzip.open('archive/'+u+'.gz'))
 rows=[];off=[];geom=[]
 for i,row in enumerate(t):
  h=pr[i]['H'];good=h is not None and np.linalg.cond(h)<1e6
  off.append(float(np.clip(np.median([phase[j] for j in range(max(0,i-2),min(i+3,len(t))) if r[j]['segment']==r[i]['segment']])+dt,-.12,.12)))
  geom.append(np.clip(cam[i]+bias,-1,1) if good else np.zeros(2))
  z={}
  for n,p in row.items():
   x,d,c=f[i,n];shoe=.45*np.clip(x@foot,-1,1) if good and (x[3]>.25 or x[-1]>.45) else 0
   z[n]=(p,off[i]*v[i,n],geom[i]+shoe)
  rows.append(z)
 for A,B,C,D in itertools.product(range(2),repeat=4):
  tr=[]
  for i,z in enumerate(rows):
   a={maps[i].get(n,n) if D else n:np.clip(p+B*d+C*c,[0,0],[94,50]).tolist() for n,(p,d,c) in z.items()}
   if A:
    for n in ctx[i]['line']:
     if (i,n) in adds:a[n]=adds[i,n].tolist()
   tr.append(a)
  seq=pack(tr,r)
  tag=''.join(k for k,on in zip('ABCD',[A,B,C,D]) if on)
  if tag:out[tag]=seq
  seq=[dict(s,b=b[i]) for i,s in enumerate(seq)]
  if tag=='ABCD':
   for i,s in enumerate(seq):
    src={};risk={};vis={}
    for n in tr[i]:
     k=(i,maps[i].get(n,n))
     if k not in f:src[n]='anonymous';risk[n]=[0.,1.,None];vis[n]='proposal';continue
     x=f[k][0];src[n]='swap' if n in maps[i] else 'ankle' if x[-1] else 'mask' if x[3] else 'prior'
     risk[n]=[x[9],x[8],None];vis[n]='proposal' if x[8] else 'unknown'
    s.update(source=src,visibility=vis,risk=risk,phase=off[i],camera=geom[i].tolist(),alternative=maps[i],swapProb=cost[i])
  out['v25' if tag=='ABCD' else tag+'E']=seq
 stats=dict(clip=u,seconds=time.monotonic()-start,swaps=sum(map(len,maps)),bridges=len(adds),samples=len(f))
 with gzip.open('runs/'+u+'.gz','wt',compresslevel=1) as h:json.dump([out,stats],h,allow_nan=False,separators=(',',':'))
 print(stats,flush=True)
if __name__=='__main__':
 pr=read('priors');ctx=read('context')
 for u,r in sorted(sequences().items()):apply(u,r,pr[u],ctx[u])
