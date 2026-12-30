import numpy as np,json,csv,os
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import maximum_filter
from scipy.special import expit
def dump(k,q):
 with open('results/'+k+'.csv','w') as f:
  w=csv.DictWriter(f,q[0]);w.writeheader();w.writerows(q)
 print(k,q,flush=True)
def match(x,y):
 if not len(x) or not len(y):return []
 a=np.asarray(x)[:,None,:];b=np.asarray(y)[None,:,:]
 i=np.maximum(0,np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2])).prod(2)
 area=lambda p:(p[:,:,2:]-p[:,:,:2]).prod(2)
 u=i/(area(a)+area(b)-i+1e-10);j,k=linear_sum_assignment(-((u>=.5)*100+u))
 return [(r,s) for r,s in zip(j,k) if u[r,s]>=.5]
def tally(name,data,th=0):
 h=m=n=0;D=[]
 for a,b in data:
  b=[v[:4] for v in b if v[-1]>=th];pairs=match(a,b);h+=len(pairs);m+=len(b);n+=len(a)
  for j,k in pairs:D.append(abs(a[j][3]-b[k][3]))
 return dict(model=name,n=n,issued=m,hits=h,precision=h/max(1,m),recall=h/n,f1=2*h/(m+n),lower_edge_mae=np.mean(D) if D else '',threshold=th)
M=json.load(open('manifests/y0.json'));Z=np.load('results/pixels0.npz')['output'].astype(float)
def decode(z):
 p=expit(z[0]);l=[]
 for y,x in zip(*np.where((maximum_filter(p,3)==p)&(p>.1))):
  dx,dy,w,h=z[3:,y,x];u=(x+dx)/56;v=(y+dy)/32
  if w>0 and h>0:l.append([u-w/20,v-h/6,u+w/20,v+h/6,p[y,x]])
 return sorted(l,key=lambda a:-a[4])[:20]
def truth(a):return [b[1:] for b in a if 3<=b[0]<=9]
data=lambda split:[(truth(a),decode(z)) for (s,x,a,_),z in zip(M,Z) if s==split]
cal=data('cal');best=max((tally('new',cal,t) for t in np.arange(.1,.96,.05)),key=lambda q:q['f1'])
out=[tally('new',data('test'),best['threshold'])]
for name in ['wide','court']:
 path='results/proposals_'+name+'.jsonl'
 if not os.path.exists(path):continue
 z={x:r for x,s,r,*_ in map(json.loads,open(path))}
 if len(z)!=48:continue
 for c in (0,32):
  out.append(tally(name+('_ball' if c else ''),[(truth(a) if not c else [b[1:] for b in a if b[0]==1],[b[1:] for b in z[x] if b[0]==c]) for s,x,a,_ in M if s=='test']))
dump('detection',out)
m=json.load(open('manifests/y1.json'));z=np.load('results/pixels1.npz')['output'].astype(float)[:,:48];q=z.reshape(len(z),48,-1).argmax(2);pred=np.stack([(q%56+.5)/56,(q//56+.5)/32],axis=2)
y=np.array([a for s,x,a,k in m]);train=np.array([s=='train' for s,*_ in m]);test=np.array([s=='test' for s,*_ in m]);a=y[:,:,:2];valid=y[:,:,2]==2
mu=np.where(valid[train,:,None],a[train],0).sum(0)/np.maximum(1,valid[train].sum(0)[:,None])
res=[]
for k,p in [('constant',mu),('learned',pred)]:
 d=np.linalg.norm(a-p,axis=2)[test[:,None]&valid]
 res.append(dict(method=k,n=len(d),median=np.median(d),p90=np.quantile(d,.9),within05=np.mean(d<=.05)))
dump('landmark24',res)
n=json.load(open('results/native.json'));r=n['frames'];b=json.load(open('results/wide.json'))
assert len(r)==901 and all(abs(r[i][2]-t)<1e-6 for i,_,t,x in b)
dump('native24',[dict(frames=len(r),seconds=n['seconds'],fps=len(r)/n['seconds'],cuts=sum(a[3] for a in r),direct=sum(a[4] for a in r),ball=sum(any(v[0]==32 for v in a[5].values()) for a in r),**tally('flow_vs_detector', [([v[1:5] for v in x if not v[0]],[v[1:] for v in r[i][5].values() if not v[0]]) for i,_,t,x in b if not r[i][4]]))])
