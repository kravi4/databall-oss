"""Decode exact native PTS. Keep imagery only in private scratch. Teacher mask labels are proxies."""
import os
from pathlib import Path
D=Path(os.environ['D'])
os.environ['YOLO_CONFIG_DIR']=str(D/'yc')
os.environ['YOLO_OFFLINE']='true'
import av,cv2,numpy as np,hashlib,gzip,json,time,sys
from fractions import Fraction
cv2.setNumThreads(1)
def decode(c,choose=None):
 u=c['id'];raw=json.load(gzip.open('inputs/native/'+u+'.json.gz'));r=raw['frames']
 with av.open(str(D/(c['game']+'.mp4')),options={'probesize':'2048','analyzeduration':'1'}) as src:
  v=src.streams.video[0];v.thread_count=2;epoch=Fraction(src.start_time or 0,av.time_base)+c['offset']
  src.seek(int((epoch-.3)/v.time_base),stream=v);n=0;sha=hashlib.sha256()
  for frame in src.decode(video=0):
   t=frame.pts*v.time_base-epoch
   if t<0:continue
   if t>=20:break
   assert frame.pts==r[n]['pts']
   im=np.ascontiguousarray(frame.to_ndarray(format='bgr24'));sha.update(im)
   if choose is None or n in choose:yield n,im,r[n]
   n+=1
 assert n==len(r) and sha.hexdigest()==raw['raw'],(n,u)
def process(c,model):
 start=time.time();u=c['id'];ts=np.load('obs/'+u+'.npz')['times'];ind={int(abs(ts-t).argmin()):i for i,t in enumerate(range(100,20000,200))}
 crops=[];idx=[];masks=[];edges=[];teacher={};meta=[];obs=[];ims=[];q=[]
 for n,im,f in decode(c,set(ind)):
  i=ind[n];pic=cv2.resize(im,(640,360))
  meta.append([i,n,f['pts'],f['ms'],hashlib.sha256(im).hexdigest()])
  if i in [2,12,22,32,42,47,57,67,77,82,92]:ims.append(pic);q.append(i)
  for j,(x,y,w,h,s,*_) in enumerate(f['people']):
   if w<7 or h<22 or s<.22:continue
   x1,x2=max(0,int(x-w*.61)),min(640,int(x+w*.61))
   y1,y2=max(0,int(y-h*.54)),min(360,int(y+h*.60))
   if min(x2-x1,y2-y1)<5:continue
   crops.append(cv2.resize(pic[y1:y2,x1:x2],(24,48)))
   idx.append([i,j,x1,y1,x2,y2,x,y+h/2,s])
  edge=cv2.Canny(pic,65,155);edge[285:]=0
  for x,y,w,h,*_ in f['people']:
   edge[max(0,int(y-h/2)):int(y+h/2),max(0,int(x-w/2)):int(x+w/2)]=0
  edges.append(np.packbits(edge>0))
 res=model.predict(ims,classes=[0],imgsz=448,device='cpu',conf=.28,verbose=False,retina_masks=True)
 for i,r in zip(q,res):
  teacher[i]=[] if r.masks is None else list(zip(r.boxes.xyxy.numpy(),r.masks.data.numpy()))
 for k,(i,j,x1,y1,x2,y2,x,y,s) in enumerate(idx):
  if not teacher.get(i):continue
  a,b,c1,d=[np.array(a) for a in zip(*[a for a,_ in teacher[i]])]
  area=(np.minimum(x2,c1)-np.maximum(x1,a)).clip(0)*(np.minimum(y2,d)-np.maximum(y1,b)).clip(0)
  iou=area/((x2-x1)*(y2-y1)+(c1-a)*(d-b)-area)
  l=iou.argmax()
  if iou[l]<.36:continue
  mask=teacher[i][l][1][y1:y2,x1:x2];masks.append(np.packbits(cv2.resize(mask.astype('uint8'),(24,48),interpolation=cv2.INTER_NEAREST)));obs.append([k,float(iou[l])])
 np.savez(D/(u+'.patch.npz'),x=np.array(crops,dtype='u1').reshape(-1,48,24,3),ix=np.array(idx).reshape(-1,9),labels=np.array(obs).reshape(-1,2),mask=np.array(masks,dtype='u1').reshape(-1,144),edges=np.stack(edges))
 Path('measurements/'+u+'.json').write_text(json.dumps(dict(frames=meta,elapsed=time.time()-start,teacher=q,patches=len(idx),matched=len(obs))))
 print(u,len(idx),len(obs),round(time.time()-start,2),flush=True)
if __name__=='__main__':
 import torch,ultralytics
 torch.set_num_threads(3)
 m=ultralytics.YOLO(str(D/'yolo11n-seg.pt'))
 clips=json.load(open('inputs/manifest.json'))
 for _ in range(2700):
  todo=[c for c in clips if not Path('measurements/'+c['id']+'.json').exists()]
  if not todo:break
  for c in todo:
   if (D/(c['id']+'.ready')).exists():process(c,m)
  time.sleep(1)
