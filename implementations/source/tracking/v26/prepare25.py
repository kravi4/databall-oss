import numpy as np,json,cv2
from pathlib import Path
cv2.setNumThreads(1)
for k in (0,1):
 a=json.load(open(f'manifests/y{k}.json'))
 x=np.stack([cv2.resize(cv2.imread(str(Path('audit/images')/Path(p).name)),(448,320),interpolation=cv2.INTER_AREA) for s,p,*_ in a])
 np.save(f'audit/high{k}.npy',x)
