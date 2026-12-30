"""No optical scoring fixture in inference. Frozen V17 positions, visual evidence and train-only gate."""
from sensors import *
from pack import pack
from scipy.special import expit
import time,itertools
gate=np.load('weights/gate20.npz')
W=gate['w']/gate['std'];bias=gate['b']-gate['mu']@W
def reliability(a,b,c,d,T,u):
 v=(b-a)/.4;w=(d-c)/.4;z=(c-b)/T;norm=np.linalg.norm
 return float(expit(np.log1p([T,u*(1-u),norm(c-b),norm(z),norm(v),norm(w),norm(v-w),norm(z-v),norm(z-w),norm(c-b-v*T),norm(c-b-w*T),norm(z-(v+w)/2)*T])@W+bias))
def bridge(tr,base,ctx,conf,policy):
 out=[l.copy() for l in tr];prob={}
 for i in range(2,len(tr)-4):
  for n,b in tr[i].items():
   if n in tr[i+1] or n not in tr[i-2]:continue
   j=next((j for j in range(i+2,min(i+12,len(tr)-2)) if n in tr[j]),None)
   if j is None or n not in tr[j+2] or any(base[k]['segment']!=base[i]['segment'] for k in range(i-2,j+3)):continue
   c=tr[j][n];T=(j-i)*.2;v=(b-tr[i-2][n])/.4
   for k in range(i+1,j):
    u=(k-i)/(j-i);p=b+(c-b)*u;score=reliability(tr[i-2][n],b,c,tr[j+2][n],T,u)
    if policy=='hold':p=b
    if policy=='velocity':p=b+v*T*u
    if policy in ['F','strict'] and (score<(.95 if policy=='strict' else .8) or min(conf[t].get(n,0) for t in (i,j))<.3):continue
    if valid(p) and n in ctx[k]['line'] and n not in out[k] and len(out[k])<10 and sum(m[0]==n[0] for m in out[k])<5 and all(math.dist(a,p)>1.25 for a in out[k].values()):
     out[k][n]=p;prob[k,n]=score
 return out,prob
def contacts(u,pr,tr):
 q=np.load('measurements/'+u+'.npz');ix=q['ix'];px=q['px'];quality=q['quality'];feet={}
 for i,l in enumerate(tr):
  h=pr[i]['H']
  if h is None:continue
  ids=np.where((ix[:,0]==i)&(quality>.42)&(ix[:,8]>.5))[0]
  if not len(ids):continue
  start=[transform(h,p) for p in ix[ids,6:8]]
  for j,k,dist in match(list(l.values()),start,2.25):
   n=list(l)[j];b=transform(h,px[ids[k]]);delta=b-start[k]
   if valid(b) and np.linalg.norm(delta)<2.4:feet[i,n]=delta*.35
 return feet
def variants(u,pr,ctx,r,strict=False):
 start=time.time();m=json.load(gzip.open('measurements/'+u+'.gz'));cam=np.load('measurements/'+u+'.npy')
 tr=[{n:np.array([x,y]) for n,k,x,y in t['p']} for t in r];foot=contacts(u,pr,tr);sw={};est={}
 for i,l in enumerate(tr):
  a=m['identity'][i];conf=m['confidence'][i]
  for n in l:
   dst=a.get(n,n)
   if n!=dst and a.get(dst)==n and min(conf[n],conf[dst])>.55 and n in ctx[i]['line'] and dst in ctx[i]['line']:sw[i,n]=dst
   est[i,n]=(foot.get((i,n),np.zeros(2)),cam[i,:2]*.35,np.array(m['phase'][i].get(n,[0,0])))
 out={};fills=0
 for bits in itertools.product([False,True],repeat=4):
  B,C,D,E=bits;tag=''.join(x for x,k in zip('BCDE',bits) if k)
  if strict and tag!='BCDE':continue
  z=[]
  for i,l in enumerate(tr):
   fr={}
   for n,p in l.items():
    a,b,c=est[i,n];x=p+B*a+C*b+E*c
    fr[sw.get((i,n),n) if D else n]=np.clip(x,[0,0],[94,50])
   z.append(fr)
  for policy in (['strict'] if strict else ['','F']+(['hold','velocity','linear'] if not tag else [])):
   if not policy and not tag:continue
   key=(tag+policy) if tag+policy!='BCDEF' else 'v20'
   f,prob=bridge(z,r,ctx,m['confidence'],policy) if policy else (z,{})
   if strict:
    for i,l in enumerate(f):
     for n in list(l):
      if (i,n) not in prob and m['confidence'][i].get(n,0)<.2 and m['quality'][i].get(n,0)<.2:del l[n]
   seq=pack([{n:p.tolist() for n,p in l.items()} for l in f],r)
   if key=='v20':
    fills=len(prob)
    for i,t in enumerate(seq):
     t.update(source={},visibility={},risk={},b=pr[i]['b'],ball_source='inherited' if pr[i]['b'] else 'unknown')
     for n in f[i]:
      orig=sw.get((i,n),n);a=(i,n) in prob
      t['source'][n]='bridge' if a else 'reassigned' if orig!=n else 'contact' if (i,n) in foot else 'inherited'
      t['visibility'][n]='inferred' if a else 'proposal' if m['quality'][i].get(orig,0)>0 else 'unknown'
      t['risk'][n]=[m['confidence'][i].get(orig),m['quality'][i].get(orig),prob.get((i,n))]
   out[key]=seq
 return out,dict(clip=u,native=len(np.load('obs/'+u+'.npz')['times']),masks=len(foot),switches=len(sw),fills=fills,phase=len([n for f in m['phase'] for n in f]),events=len(m['events']),seconds=time.time()-start)
def main(strict=False):
 pr=read('priors');ctx=read('context');old=json.load(gzip.open('baseline/predictions.json.gz'))['v17']
 folder=Path('iteration' if strict else 'runs');folder.mkdir(exist_ok=True)
 for u in sorted(pr):
  y,a=variants(u,pr[u],ctx[u],old[u],strict)
  if not strict:
   v=json.load(gzip.open('controls/'+u+'.gz'))[0]
   y.update({k:v[k] for k in ['v18','v19']})
  with gzip.open(folder/(u+'.gz'),'wt',compresslevel=1) as f:json.dump([y,a],f,separators=(',',':'))
  print(u,a,flush=True)
if __name__=='__main__':main()
