"""All features are independent of optical references."""
from previous22 import *
from geometry21 import bundle,warp
def digit(n):
 return 100 if n[1:]=='00' else int(n[1:])
def visual(u,r,pr):
 obs,gaps,f,phase,c=extract(u,r,pr)
 seg=[z['segment'] for z in r];tr=tracks(r)
 paths,links=bundle(pr,seg,json.load(open('cache/'+u+'.json'))['data'],c)
 b=np.load('features/'+u+'.npz');ix=b['ix'];box=b['box'];ocr=b['ocr'].astype(float)/255
 a=np.load('pose/'+u+'.npz');pose=dict(zip(a['idx'],a['points']))
 app=np.load('embedding/'+u+'.npz')['x'].astype(float)
 sw,alt=resolve(tr,seg,f);feats={};groups=defaultdict(list);rowkey={};toks={}
 for i,L in enumerate(tr):
  h=pr[i]['H'];meta={n:k for n,k,x,y in r[i]['p']}
  ids=np.flatnonzero((ix[:,0]==i)&np.isfinite(box[:,5:7]).all(1))
  lookup={list(L)[j]:ids[k] for j,k,d in match(list(L.values()),box[ids,5:7].tolist(),2.5)}
  for n,p in L.items():
   key=i,n;t=(n,meta[n],seg[i]);toks[key]=t
   x,delta,cam,conf,q=obs[key]
   ank=[0.,0.,0.]
   if n in lookup:
    k=lookup[n];rowkey[key]=k;groups[t].append((i,k))
    if k in pose and h is not None:
     xy=pose[k][15:17];valid=xy[:,2]>.45
     if valid.any():
      shoe=np.average(xy[valid,:2],axis=0,weights=xy[valid,2])
      foot=project(h,shoe)
      if foot is not None and math.dist(p,foot)<4:ank=[*(np.array(foot)-p),float(xy[valid,2].mean())]
   if paths[i] is not None and h is not None:
    qxy=warp(np.linalg.inv(h),[p])
    refined=warp(paths[i],qxy)[0]
    cam=np.clip(refined-p,-1.2,1.2)
   feats[key]=(np.r_[x,ank],delta,cam)
 votes={}
 for t,items in groups.items():
  chosen=[k for i,k in items[::3]]
  values=ocr[chosen]
  vote=np.log1p(20*values[:,:101]*(1-values[:,101:])).mean(0)
  votes[t]=(vote,app[chosen].mean(0),len(chosen))
 pairs={}
 for (i,n),v in sw.items():
  if n>v:continue
  assert sw[i,v]==n and n[0]==v[0] and v!=n
  diff=[];evidence=[];appearance=[]
  for name,other in ((n,v),(v,n)):
   t=toks[i,name]
   if t in votes:
    a,e,cnt=votes[t];diff.append(a[digit(other)]-a[digit(name)]);evidence.append(cnt)
    def sim(m):
     gallery=[w[1] for k,w in votes.items() if k[0]==m and k!=toks[i,m]]
     return np.mean(np.array(gallery)@e) if gallery else 0.
    appearance.append(sim(other)-sim(name))
   else:diff.append(0.);evidence.append(0);appearance.append(0.)
  rec=f['identity'][i].get(n)==v and f['identity'][i].get(v)==n
  j=min(f['confidence'][i].get(n,0),f['confidence'][i].get(v,0))
  x=np.array([1,int(rec),j,min(diff),sum(diff),np.log1p(min(evidence)),min(appearance),sum(appearance),min(1,math.dist(tr[i][n],tr[i][v])/20)])
  pairs[i,n,v]=x
 return feats,pairs,gaps,phase,c,links,groups,toks,ocr
