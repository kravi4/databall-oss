"""Precompute appearance, jersey and native timing observations without optical labels."""
from sensors import *
from scipy.special import softmax
from scipy.signal import find_peaks
def jersey(n):return 100 if n[1:]=='00' else int(n[1:])
def tracks(seq):
 return [{n:np.array([x,y]) for n,k,x,y in r['p']} for r in seq]
def compute(u,base,pr,ctx):
 tr=tracks(base);ft=np.load('features/'+u+'.npz');idx=ft['ix'][:,0];b=ft['box'];ocr=ft['ocr'].astype(float)/255
 app=np.load('embedding/'+u+'.npz');x=app['x'].astype(float)
 tokens=defaultdict(list);history=defaultdict(list);points={};support={};phase={};appear={}
 native=read('native/'+u)['frames'];times=np.array([z['ms'] for z in native]);a=np.load('obs/'+u+'.npz')['anchors'];ball=[]
 for i,r in enumerate(base):
  H=pr[i]['H'];ix=np.flatnonzero((idx==i)&np.isfinite(b[:,5:7]).all(1)&(app['q']>.35));l=tr[i];t=i*200+100
  if H is not None:
   for j in np.where(abs(times-t)<101)[0]:
    for xx,yy,w,h,q,*_ in native[j]['balls'][:3]:
     if q<.15:continue
     p=transform(H,(xx,yy))
     if valid(p):ball.append([times[j],*p,q,i])
  for j,k,dist in match(list(l.values()),b[ix,5:7].tolist(),2.8):
   name=list(l)[j];f=ix[k];appear[i,name]=f
   history[name].append((i,f));support[i,name]=1-dist/3
  for n,k,xx,yy in r['p']:
   tokens[k].append((i,n))
   if H is None or (i,n) not in appear:continue
   v=appear[i,n];xy=b[v,:2];neigh=[]
   for j in np.where(abs(times-t)<=75)[0]:
    p=min(([a,c+h*.5] for a,c,w,h,q,*_ in native[j]['people'] if q>.45),key=lambda p:math.dist(p,[xy[0],xy[1]+b[v,3]/2]),default=None)
    if p is None:continue
    z=transform(H,p)
    if math.dist(z,l[n])<2.5:neigh.append([times[j]-t,*z])
   if len(neigh)>=3:
    arr=np.array(neigh);offset=arr[:,0];X=np.c_[np.ones(len(arr)),offset/100]
    beta=np.linalg.lstsq(X,arr[:,1:],rcond=None)[0]
    if np.linalg.norm(beta[1])<2.5:phase[i,n]=(.32*(beta[0]-l[n])).tolist()
 # Estimate gallery on disjoint temporal blocks, update identities atomically within each frame.
 scores={}
 for k,items in tokens.items():
  n=items[0][1];start=items[0][0];end=items[-1][0]
  samples=[appear[i,n] for i,_ in items if (i,n) in appear][::4]
  if not samples:continue
  cand={n}|{m for m in ctx[start]['line'] if m[0]==n[0]}
  for m in sorted(cand):
   jj=[f for i,f in history[m] if i<start-2 or i>end+2][::4]
   look=0.
   if len(jj)>=2:look=float(np.mean(x[samples]@x[jj].T))
   vote=float(np.sum(np.log1p(20*ocr[samples,jersey(m)]*(1-ocr[samples,101]))))
   scores[k,m]=float(np.clip(vote,0,5)+look*.85)
 identity=[];amb=[];qrows=[]
 for i,r in enumerate(base):
  names={n:k for n,k,x1,y1 in r['p']};mapping={};conf={}
  for team in ['H','A']:
   ns=[n for n in names if n.startswith(team)]
   if not ns:continue
   mat=np.array([[scores.get((names[n],m),0)+1.5*(n==m) for m in ns] for n in ns])
   a1,b1=linear_sum_assignment(-mat)
   for j,k in zip(a1,b1):
    mapping[ns[j]]=ns[k];conf[ns[j]]=float(softmax(mat[j])[k])
  identity.append(mapping);amb.append(conf);qrows.append({n:support.get((i,n),0.) for n in names})
 # Detect ball crossings, release-like separation and catch candidates using video-only geometry.
 events=[];path=[]
 for i in range(len(tr)):
  z=[p for p in ball if p[-1]==i]
  if not z:continue
  s=max(z,key=lambda p:p[3]);t,xx,yy,q,_=s
  dist,n=min([(math.dist(v,[xx,yy]),n) for n,v in tr[i].items()]+[(100,None)])
  path.append((t,xx,yy,q,i,dist,n))
 for l,h in zip(path,path[1:]):
  if h[0]-l[0]>450 or base[h[4]]['segment']!=base[l[4]]['segment'] or math.dist(h[1:3],l[1:3])>25:continue
  if (l[1]-47)*(h[1]-47)<0:
   events.append(['ball_midcourt',float(l[0]+(47-l[1])*(h[0]-l[0])/(h[1]-l[1])),l[0],h[0]])
  if l[5]<3<h[5] or h[5]<3<l[5]:
   events.append(['separation' if l[5]<3 else 'approach',(l[0]+h[0])/2,l[0],h[0]])
 return dict(identity=identity,confidence=amb,quality=qrows,phase=[{n:phase[i,n] for n in tr[i] if (i,n) in phase} for i in range(100)],events=events,anchors=a.tolist())
if __name__=='__main__':
 pr=read('priors');ctx=read('context');old=json.load(gzip.open('baseline/predictions.json.gz'))['v17']
 for u in sorted(pr):
  o=compute(u,old[u],pr[u],ctx[u])
  with gzip.open('measurements/'+u+'.gz','wt') as g:json.dump(o,g)
  print(u,len(o['events']),flush=True)
