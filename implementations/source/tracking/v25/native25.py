from ingest.footage_tracks import Detector
import cv2,av,numpy as np,json,time,os,hashlib
from pathlib import Path
p=Path(os.environ['R'])/'var/footage';movie=p/'0042200401-sample.mp4'
wide=Detector(p/'court.onnx');t=time.monotonic();rows=[];prev=None;tracks={};k=0
with av.open(str(movie)) as c:
 for i,f in enumerate(c.decode(video=0)):
  g=f.to_ndarray(format='gray');h,w=g.shape
  cut=prev is not None and np.mean(cv2.absdiff(g,prev))>45
  if cut:tracks={}
  if tracks:
   ids=list(tracks);pt=np.array([tracks[j][1:5] for j in ids],np.float32).reshape(-1,2,2)
   grid=pt[:,0,None]+np.array([[.5,.5],[.3,.4],[.7,.4],[.5,.2],[.5,.75]],np.float32)*(pt[:,1,None]-pt[:,0,None])
   a=grid.reshape(-1,2)*[w,h];a=a.astype('float32')
   b,s,e=cv2.calcOpticalFlowPyrLK(prev,g,a,None);aa,ss,_=cv2.calcOpticalFlowPyrLK(g,prev,b,None)
   good=((s*ss).ravel()>0)&(np.linalg.norm(aa-a,axis=1)<2.)
   for j,d,ok in zip(ids,(b-a).reshape(-1,5,2),good.reshape(-1,5)):
    if ok.sum()<3:del tracks[j];continue
    tracks[j][1:5]=np.clip(np.array(tracks[j][1:5])+np.tile(np.median(d[ok],axis=0)/[w,h],2),0,1).tolist()
  direct=i%6==0 or cut
  if direct:
   det=wide(f)[0];new={}
   for r in sorted(det,key=lambda r:-r[-1]):
    dist,j=min([(np.linalg.norm(np.subtract(v[1:5],r[1:5])),j) for j,v in tracks.items() if r[0]==v[0]]+[(.065,-1)])
    if j<0:k+=1;j=k
    else:del tracks[j]
    new[j]=r
   tracks=new
  rows.append([i,f.pts,f.time,bool(cut),bool(direct),dict(tracks)]);prev=g
assert all(x[2]<y[2] for x,y in zip(rows,rows[1:]))
json.dump(dict(seconds=time.monotonic()-t,sha=hashlib.sha256(movie.read_bytes()).hexdigest(),weights=wide.hash,frames=rows),open('results/native.json','w'))
