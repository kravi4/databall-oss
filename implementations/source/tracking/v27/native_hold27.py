from ingest.footage_tracks import Detector
import json,av,os,hashlib
from pathlib import Path
p=Path(os.environ['R'])/'var/footage';movie=p/'0042200401-sample.mp4'
net=Detector(p/'court.onnx')
data=[json.load(open(f)) for f in ['control/native24.json','control/native25.json','control/native26.json','results/native.json']]
assert all(r['sha']==hashlib.sha256(movie.read_bytes()).hexdigest() for r in data)
out=[]
with av.open(str(movie)) as c:
 for i,f in enumerate(c.decode(video=0)):
  if i%12!=5 or any(z['frames'][i][4] for z in data):continue
  out.append([i,f.pts,f.time,net(f)[0]])
json.dump(out,open('control/held27.json','w'))
