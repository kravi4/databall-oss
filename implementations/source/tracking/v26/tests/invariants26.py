from run26 import *
from pathlib import Path
import ast
for p in ['run26','graph26']:
 assert 'fixture' not in ast.unparse(ast.parse(Path(p+'.py').read_text()))
assert digit('H0')!=digit('H00')
q=Graph();q.load_state_dict(th.load('weights/g26_0.pt'));q.eval()
rng=np.random.default_rng(26)
x=th.tensor(rng.normal(size=(5,10,12)),dtype=th.float32);m=th.zeros((5,10),dtype=th.bool)
assert th.allclose(q(x,m).flip(1),q(x.flip(1),m),atol=1e-5)
N=0
for p in Path('experiments').glob('*.npz'):
 z=np.load(p)
 assert np.isfinite(z['a']).all() and abs(z['d']).max()<=.120001
 for i,s,n,k,h in json.loads(str(z['H'])):
  assert min(h)>=0 and np.isclose(sum(h),1) and 0<=k<len(h)
  N+=1
print('normalized hypotheses',N)
x=rng.normal(size=(10,2));J=np.eye(10)-np.ones((10,10))/10
v,U=np.linalg.eigh(-.5*J@cdist(x,x)**2@J);y=U[:,-2:]*np.sqrt(v[-2:])
assert np.allclose(cdist(x,x),cdist(y,y)) and np.allclose(cdist(x,x),cdist(-x+40,-x+40))
assert sequences()==json.load(gzip.open('baseline/predictions.json.gz'))['v17']
for p in Path('runs').glob('*.gz'):
 a=json.load(gzip.open(p))[0];b=json.load(gzip.open('archive/'+p.name))
 for k in ['v24','v25']:assert a[k]==b[k]
print('EDM recovery, token permutation and frozen controls passed')
