import cv2 as cv, numpy as np,json,re,csv
from collections import defaultdict
cv.setNumThreads(1);cv.setRNGSeed(25)
X=np.load('audit/high1.npy');M=json.load(open('manifests/y1.json'));groups=defaultdict(list)
for i,(s,x,y,k) in enumerate(M):
 if s!='test':continue
 clip,f=x.split('/')[-1].split('_jpg')[0].rsplit('-',1)
 groups[clip].append((int(f),i))
rows=[]
for key,L in groups.items():
 a=sorted(L)
 for (t,i),(u,j) in zip(a,a[1:]):
  l,r=[cv.cvtColor(X[k],cv.COLOR_BGR2GRAY) for k in [i,j]]
  p=cv.goodFeaturesToTrack(l,600,.01,6)
  q,v,_=cv.calcOpticalFlowPyrLK(l,r,p,None);p1,b,_=cv.calcOpticalFlowPyrLK(r,l,q,None)
  ok=(v*b).ravel().astype(bool)&(np.linalg.norm(p1-p,axis=2).ravel()<1.5)
  H,w=cv.findHomography(p[ok],q[ok],cv.RANSAC,3) if ok.sum()>=12 else (None,None)
  good=H is not None and w.sum()>=15 and np.linalg.cond(H)<1e6
  y,z=[np.array(M[k][2]) for k in (i,j)];vis=(y[:,2]==2)&(z[:,2]==2)
  if not vis.any():continue
  P=y[vis,:2];Q=z[vis,:2];size=np.array([448,320])
  Z=cv.perspectiveTransform((P*size)[:,None],H)[:,0]/size if good else P
  for a1,a2 in zip(np.linalg.norm(P-Q,axis=1),np.linalg.norm(Z-Q,axis=1)):
   rows.append(dict(i=i,j=j,delta=u-t,accepted=int(good),static=a1,flow=a2))
with open('results/camera25.csv','w') as f:
 w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
