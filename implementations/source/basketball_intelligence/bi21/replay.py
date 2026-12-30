from base import *
from scipy.stats import binom
for p,h in json.loads(Path('../bi20/analyst_inputs.json').read_text()).items():
 if p.startswith('../../'):
  with open(p,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,p
r=q(f"from '{v}/search.parquet' order by overall").df()
assert len(r)==115375 and r.id.nunique()==23075
p=np.where(r.testable,binom.sf(np.where(r.delta>0,r.posh,r.negh)-1,r.posh+r.negh,.5),1)
assert (np.sort(p)*len(p)*np.sum(1/np.arange(1,len(p)+1))/np.arange(1,len(p)+1)>.05).all()
t=r.head(50);assert (t.metric=='rim').sum()==49 and (np.sign(t.delta)*t.deltah*t.testable>=1).sum()==23
a=r.iloc[8321];assert 'Castle' in a.dstname and a.metric=='dunk' and round(a.deltaf,2)==2.03
print(len(r),r.id.nunique(),a.srcname,a.dstname,a.deltaf,a.overall)
