import unittest,ast
from run20 import *
from verify20 import rows
class Checks(unittest.TestCase):
 def test_counts(self):
  scores=[r for r in rows('scores') if r['group']=='All']
  for version,hits in zip(range(14,20),[30423,30948,30911,32673,33038,32951]):
   row=next(r for r in scores if r['model']=='v'+str(version));self.assertEqual(int(row['hits']),hits);self.assertEqual(int(row['success']),5)
  self.assertEqual(len(scores),41)
  self.assertTrue(all(int(r['eligible'])==68670 and int(r['spans'])==80 for r in scores))
  self.assertEqual(sum(int(r['native']) for r in rows('performance')),50393)
  self.assertEqual(len(rows('initialized')),160)
  self.assertEqual(len(rows('segmentation')),84)
 def test_no_truth(self):
  for p in ['run20.py','signal20.py','segment20.py','gate20.py','camera20.py','frames20.py']:
   tree=ast.parse(Path(p).read_text())
   for call in (z for z in ast.walk(tree) if isinstance(z,ast.Call)):
    for k in ['fixture','alignment.csv','manual.csv','landmarks.csv']:self.assertNotIn(k,ast.unparse(call))
 def test_contact(self):
  H=np.array([[2.,0,4],[0,3,2],[0,.001,1]])
  for p in [[0,0],[47,25],[94,50]]:self.assertTrue(np.allclose(transform(np.linalg.inv(H),transform(H,p)),p))
 def test_boundary(self):
  z=[dict(A1=np.array([5.,5.])) for k in range(9)];z[4]={};ctx=[dict(line=['A1']) for _ in z]
  c=[dict(A1=.9) for _ in z];base=[dict(segment=int(i>3)) for i in range(len(z))]
  self.assertFalse(bridge(z,base,ctx,c,'linear')[0][4])
  for t in base:t['segment']=0
  self.assertTrue(bridge(z,base,ctx,c,'linear')[0][4])
  c[3]['A1']=0;self.assertFalse(bridge(z,base,ctx,c,'F')[0][4])
  ctx[4]['line']=[];self.assertFalse(bridge(z,base,ctx,c,'linear')[0][4])
  z[5]={};z[6]={};z[7]={};z[8]={}
  self.assertFalse(bridge(z,base,ctx,c,'linear')[0][4])
 def test_ids(self):
  for p in Path('measurements').glob('*.gz'):
   z=json.load(gzip.open(p))
   for r in z['identity']:
    self.assertEqual(set(r),set(r.values()))
    self.assertTrue(all(k[0]==v[0] for k,v in r.items()))
 def test_native(self):
  for p in Path('measurements').glob('*.json'):
   a=json.loads(p.read_text())['frames'];self.assertEqual(len(a),100)
   self.assertTrue(all(len(r[4])==64 and abs(100+200*r[0]-r[3])<=22 for r in a))
   self.assertTrue(all(l[2]<r[2] for l,r in zip(a,a[1:])))
 def test_time_sign(self):
  a=[0,1,2,3];self.assertEqual([a[j-2] if j>=2 else None for j in range(4)],[None,None,0,1])
 def test_oracle(self):
  h=int(rows('oracle_summary')[0]['held'])
  self.assertEqual(h,int(next(r for r in rows('scores') if r['group']=='All' and r['model']=='v20')['success']))
 def test_short(self):
  self.assertEqual(bridge([],[],[],[],'F'),([],{}))
if __name__=='__main__':unittest.main()
