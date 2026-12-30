"""Choose one original local game via D and a clip ID and frame ordinal. No references or predictions."""
from frames20 import *
def export(u,k,out):
 clip=next(c for c in json.load(open('inputs/manifest.json')) if c['id']==u)
 h=json.load(open('measurements/'+u+'.json'))['frames']
 img=None
 for n,im,f in decode(clip,{k}):
  digest=hashlib.sha256(im).hexdigest()
  for _,j,pts,t,sha in h:
   if j==n:assert pts==f['pts'] and digest==sha
  name=out/f"{u}_{n}_{f['pts']}_{digest}.png";img=im
 if img is None:raise IndexError(k)
 assert cv2.imwrite(str(name),img)
 assert hashlib.sha256(cv2.imread(str(name)).tobytes()).hexdigest()==digest
 print(name.name)
if __name__=='__main__':export(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
