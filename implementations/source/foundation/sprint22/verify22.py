from paths22 import *
from scoring22 import score
import json
results=json.loads(Path('evidence/results.json').read_text())
z=np.load(O/'J.npz')
pred=np.load(O/'pred.npz');rows=np.load(O/'rows.npz')
audit=dict()
for key in pred.files:
 k=int(key[0]);p=pred[key]
 a=take(z['x'],z['ids'][:,:k])
 r,m=score(p,a,z['call'])
 assert np.array_equal(rows[key],r)
 for f,v in m.items():assert abs(results[key][f]-v)<1e-9
 if key in ['119','121','1full','221','2full','2game','2return','2static']:
  hit=norm(p-a)<=5
  assert (hit.all((1,2))==r[:,2]).all()
  audit[key]=dict(n=len(r),wins=int(r[:,2].sum()),hits=int(hit.sum()),outside=int(((p<0)|(p>[94,50])).any(-1).sum()),rotation=int(r[z['call']==3,2].sum()),by={str(c):[int((z['call']==c).sum()),int(r[z['call']==c,2].sum())] for c in range(1,5)})
for k in [1,2]:
 post=np.load(O/f'post{k}.npy')
 assert np.allclose(post.sum(-1),1)
for key in ['221','2branch','2selected8']:
 p=np.load(O/(key+'.npy'))
 a=take(z['x'],z['ids'][:,:2])
 assert np.allclose((norm(p-a[:,None])<=5).mean((2,3)).max(1).mean(),results[key]['oracle'])
assert np.unique(z['roster']).size==12000
print(len(pred.files),audit)
Path('evidence/verified.json').write_text(json.dumps(audit,indent=2))
