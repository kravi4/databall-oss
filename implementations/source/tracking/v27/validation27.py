from features21 import *
from verify20 import rows
from geometry21 import dlt,warp,ransac
from previous22 import motion,resolve
from follow21 import rts
from pack import pack
import unittest,ast,pyarrow.parquet as pq

def consensus(x,sd):
 x=np.array(x);sd=np.array(sd);assert (sd>0).all()
 return np.average(x,axis=0,weights=1/sd**2)
def reviewer_fit(points):
 # balanced targets x reviewers x 2; robust estimate of constrained reviewer effects
 y=np.array(points,float);mu=np.median(y,axis=1);b=np.zeros_like(y[0])
 for _ in range(10):
  v=y-mu[:,None]-b
  w=1/np.maximum(1,np.linalg.norm(v,axis=2)/3)
  b=np.sum(w[:,:,None]*(y-mu[:,None]),axis=0)/w.sum(0)[:,None]
  b-=b.mean(0)
  mu=np.sum(w[:,:,None]*(y-b),axis=1)/w.sum(1)[:,None]
 return mu,b
def factorial():
 scores={r['model']:int(r['hits']) for r in rows('scores') if r['group']=='All'}
 def key(z):return ''.join(c for c in 'ABCDE' if c in z) if 0<len(z)<5 else 'v27' if z else 'fusion'
 effects=[]
 for k in 'ABCDE':
  d=[]
  for p in itertools.permutations('ABCDE'):
   s=p[:p.index(k)]
   d.append(scores[key(s+(k,))]-scores[key(s)])
  effects.append(dict(component=k,shapley=np.mean(d),minimum=min(d),maximum=max(d)))
 assert abs(sum(s['shapley'] for s in effects)-(scores['v27']-scores['fusion']))<1e-8
 dump('effects',effects)
class Test(unittest.TestCase):
 def test_dlt(self):
  x=np.random.default_rng(21).uniform(0,40,(30,2));y=warp(np.array([[3,2,15],[1,3,-5],[.004,.006,1]]),x);v=y.copy();v[:4]+=80
  np.testing.assert_allclose(warp(ransac(x,v),x),y,atol=1.e-6)
  with self.assertRaises(ValueError):dlt(x*0,y)
 def test_mirror(self):
  h=np.array([[-1,0,94],[0,1,0],[0,0,1]])
  np.testing.assert_allclose(warp(h,warp(h,[[2,3]])),[[2,3]])
 def test_review_points(self):
  self.assertAlmostEqual(consensus([500,506],[2,4]),501.2)
  x=np.array([[0,0],[3,8],[100,100]])
  z,b=reviewer_fit(x[:,None]+np.array([[2,0],[-2,0]]))
  np.testing.assert_allclose(z,x);np.testing.assert_allclose(b[0],[2,0])
 def test_time(self):
  x=np.arange(20);y=x*1.002+.23;y[4]+=2
  a=timefit(x,y);self.assertTrue((np.diff(a)>0).all());self.assertLess(np.median(abs(a-(x*1.002+.23))),.04)
  with self.assertRaises(ValueError):timefit([2,2],[1,1])
 def test_cuts(self):
  x=np.zeros((12,1,2));x[6:]=4
  np.testing.assert_allclose(motion(x,np.arange(12)//6,np.ones((12,1),bool)),x)
  seq=pack([{'H1':[0,1]}]*2,[{'segment':0},{'segment':1}])
  self.assertNotEqual(seq[0]['p'][0][1],seq[1]['p'][0][1])
 def test_cov(self):
  xf,xs,v=rts([[1,2]]*10)
  self.assertTrue(np.all(np.linalg.eigvalsh(v)>0));np.testing.assert_allclose(xs,xf)
 def test_swaps(self):
  x=[{'A1':[1,2],'A2':[2,2]}]*5
  a,_=resolve(x,[0]*5,{'identity':[{'A1':'A2','A2':'A1'}]*5,'confidence':[{'A1':.9,'A2':.95}]*5})
  self.assertEqual(len(a),10);self.assertTrue(all(a[t,n]!=n and a[t,a[t,n]]==n for (t,n) in a))
 def test_blind(self):
  for p in ['run23.py','extract23.py','cue23.py','features21.py','graph22.py']:
   for n in ast.walk(ast.parse(Path(p).read_text())):
    if isinstance(n,ast.Call):
     self.assertNotIn('fixture',ast.unparse(n))
 def test_seal(self):
  assert len(list(Path('runs').glob('*.gz')))==84
  for f in Path('runs').glob('*.gz'):
   d=json.load(gzip.open(f))[0]['v27']
   seen={}
   for i,r in enumerate(d):
    self.assertEqual(len(r['p']),len(set(x[0] for x in r['p'])))
    for n,k,x,y in r['p']:
     assert 0<=x<=94 and 0<=y<=50 and (0<=r['risk'][n][-1]<=1 if r['source'][n]=='bridge' else r['risk'][n][-1] is None)
     if k in seen:assert seen[k]==(n,i-1,r['segment'])
     seen[k]=(n,i,r['segment'])
 def test_review(self):
  # Class labels use a different consensus model.
  from review22 import consensus
  a=consensus([[0,0,1],[1,-1,1],[0,0,0],[1,1,1]],2)
  assert list(a.argmax(1))==[0,1,0,1] and np.allclose(a.sum(1),1)
  assert len(rows('blind_queue'))==853 and len(rows('forensic'))==4325
  assert all(r['player']!=r['alternate'] for r in rows('forensic'))
 def test_controls(self):
  saved={(r['model'],r['group']):r for r in csv.DictReader(open('control/scores.csv'))}
  for r in rows('scores'):
   if r['model'] in ['v14','v15','v16','v17','v18','v19','v20','v21']:
    self.assertEqual(r,saved[r['model'],r['group']])
  self.assertEqual(sum(r['model']=='v27' for r in rows('spans')),80)
  self.assertEqual(sum(int(r['total']) for r in rows('player')),68670)
 def test_numerical(self):
  t=pq.read_table('results/tracks.parquet');assert len(t)>64000
  assert len(rows('pulse_records'))==666 and sum(int(r['records']) for r in rows('pulse_records'))==19440900
  assert len(rows('annotation_queue'))==721
if __name__=='__main__':factorial();unittest.main()
