from ingest.footage_tracks import Detector
import cv2,av,numpy as np,json,time,os,hashlib
from pathlib import Path
p=Path(os.environ['R'])/'var/footage';movie=p/'0042200401-sample.mp4'
wide=Detector(p/'wide.onnx');t=time.monotonic();rows=[];prev=None;tracks={};k=0
for name,net in [('wide',wide),('court',Detector(p/'court.onnx'))]:
 with open('results/proposals_'+name+'.jsonl','w') as out:
  for line in open('manifests/images.jsonl'):
   task,role,x,d=json.loads(line)
   if role!="test" or task or not d:continue
   a=cv2.imread('audit/images/'+Path(x).name);start=time.monotonic();r=net(av.VideoFrame.from_ndarray(a,format='bgr24'))[0]
   print(json.dumps([x,role,r,time.monotonic()-start,net.hash]),file=out,flush=True)
