"""Diagnostics computed solely from archived predictions. No model calls."""
import numpy as np, json,os
from pathlib import Path
k=Path(os.environ['K'])
z=np.load(k/'timeline.npz')
u=np.load(k/'Frows.npz')
p=z['alert'];a=z['BCDEF'][:,2:]>5
bins=[]
for b in np.arange(5):
 m=(p*5).astype(int)==b
 if m.any():bins.append([int(m.sum()),float(p[m].mean()),float(a[m].mean())])
v=np.argsort(u['prior'][:,0])[-120:];w=np.argsort(u['BCDEF'][:,0])[-120:]
out=dict(bins=bins,constant=float(a.mean()*(1-a.mean())),overlap=int(len(set(v)&set(w))),recovered=int(((u['prior'][:,4]==0)&(u['BCDEF'][:,4]==1)).sum()))
assert np.allclose((z['BCDEF']**2).mean(1),u['BCDEF'][:,0],atol=.0001)
print(out)
Path('evidence/calibration.json').write_text(json.dumps(out))
