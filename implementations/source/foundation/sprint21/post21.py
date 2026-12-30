from pathlib import Path
import numpy as np,os,json
n=Path(os.environ['N'])
z=np.load(n/'I.npz');p=np.load(n/'latent.npz')
out={}
for tag in ('pre','cold','support','heuristic'):
 v=np.load(n/f'paths2-{tag}.npz');h=v['hits']
 out[tag]=dict(rotStrict=float((h[z['call'][:120]==3,0]==1).mean()),oracle=float(h.max(1).mean()),distinct=float(np.mean([len(set(row.tobytes() for row in a)) for a in v['paths']])))
a=p['activity'].argmax(2);labels=z['a']
out['recall']=[float((a[labels==i]==i).mean()) for i in range(6)]
out['strict']=int((np.load(n/'paths2-pre.npz')['hits'][:,0]==1).sum())
out['equal']=int((np.load(n/'paths2-pre.npz')['hits'][:,0]==np.load(n/'paths2-heuristic.npz')['hits'][:,0]).sum())
print(out)
Path('evidence/post.json').write_text(json.dumps(out))
