import cv2,json,numpy as np,hashlib
from collections import defaultdict
from pathlib import Path
lab=defaultdict(list);cv2.setNumThreads(1)
for split in ['train','valid','test']:
 d=json.load(open(f'manifests/{split}.json'));ix={r['id']:r for r in d['images']}
 for a in d['annotations']:
  r=ix[a['image_id']];x,y,w,h=a['bbox'];W,H=r['width'],r['height']
  lab[split+'/'+r['file_name']].append([a['category_id'],x/W,y/H,(x+w)/W,(y+h)/H])
D=Path('audit/images')
for t in [0,1]:
 X=[];meta=[];seen={}
 for task,s,x,d in map(json.loads,open('manifests/images.jsonl')):
  if task!=t or not d or not x.endswith('.jpg'):continue
  p=D/Path(x).name
  assert hashlib.sha256(p.read_bytes()).hexdigest()==d
  a=cv2.imread(str(p));f=cv2.resize(a,(224,128),interpolation=cv2.INTER_AREA)
  k=hashlib.sha256(f.tobytes()).hexdigest()
  if k in seen:
   assert seen[k]==s
   continue
  y=lab[x]
  if t:
   q=p.with_suffix('.txt')
   if not q.exists() or not q.read_text().strip():continue
   y=np.array(q.read_text().splitlines()[0].split()[5:],float).reshape(48,3).tolist()
  seen[k]=s;X.append(f);meta.append([s,x,y,k])
 np.save('audit/x%d.npy'%t,X);json.dump(meta,open('manifests/y%d.json'%t,'w'))
 print(t,len(X),{s:sum(a==s for a,*_ in meta) for s in ['train','test','cal']})
