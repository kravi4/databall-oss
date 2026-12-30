import os,numpy as np,json
from pathlib import Path
p=Path(os.environ['J'])
with np.load(p/'Erows.npz') as f:
 a=f['BCDEF']
 idx=np.argsort(a[:,0])[-120:]
 out=dict(topShare=a[idx,0].sum()/a[:,0].sum(),median=float(np.median(np.sqrt(a[:,0]))),firstFrame=int((a[:,6]==0).sum()),anyFail=int((a[:,4]==0).sum()))
 for k in ['prior','old15','base']:
  out[k]=[int(((a[:,4]==i)&(f[k][:,4]==1-i)).sum()) for i in [1,0]]
 print(out)
 Path('evidence/tails.json').write_text(json.dumps(out,default=float))
