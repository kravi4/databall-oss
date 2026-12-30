from ingest.footage_tracks import Detector
from pathlib import Path
import time,os,av,csv,json,hashlib
p=Path(os.environ['R'])/'var/footage';movie=p/'0042200401-sample.mp4'
data=[]
for name in ['wide','court']:
 model=Detector(p/(name+'.onnx'));t=time.monotonic();rows=[]
 with av.open(str(movie)) as c:
  for i,f in enumerate(c.decode(video=0)):
   if i%3:continue
   det=model(f)[0];rows.append([i,f.pts,f.time,det])
 assert all(b[2]>a[2] for a,b in zip(rows,rows[1:]))
 data.append(dict(model=name,hash=model.hash,sample=hashlib.sha256(movie.read_bytes()).hexdigest(),decoded=i+1,sampled=len(rows),seconds=time.monotonic()-t,people=sum(d[0]==0 for *_,L in rows for d in L),ball_frames=sum(any(d[0]==32 for d in L) for *_,L in rows)))
 json.dump(rows,open('results/'+name+'.json','w'))
 print(data[-1],flush=True)
with open('results/raw.csv','w') as f:
 w=csv.DictWriter(f,data[0]);w.writeheader();w.writerows(data)
