"""Descriptive only, after scoring. Never changes predictions or thresholds."""
from scene import *
d=np.load(R/'drift.npz')['F']>3
z=np.load(R/'groups.npz')
y=np.take_along_axis(np.load(R/'T.npy',mmap_mode='r')[:,grid+50],z['ids'][:,None,:,None],axis=2)
p=np.load(R/'panel.npz')['Full']
w=(np.linalg.norm(p-y,axis=-1)<=5).all((1,2))
interval=np.arange(201)[None,:]/25
j=(5+np.asarray(streams[1][:1200])[:,None]%7)/2
out={}
for k,m in dict(any=d.any(1),clean=~d.any(1),wipe=wipe).items():
    out[k]=[int(m.sum()),int((w&m).sum()),int(d[m].sum())]
out['cut250ms']=int((d&(abs(interval-j)<=.25)).sum())
out['first500ms']=int(d[:,:13].sum())
out['total']=int(d.sum())
print(out)
Path('evidence/post.json').write_text(json.dumps(out,indent=2))
