import numpy as np
from flight25 import solve
from time25 import align
from persistent import digit
from run25 import swaps
assert digit('H00')!=digit('H0')
ts=np.linspace(-.5,.5,9);eyes=np.tile([45.,125,35],(len(ts),1));eyes[:,0]+=ts*6
p=np.stack([41+8*ts,22-5*ts,8+3*ts-16.087*ts**2],1)
g=eyes[:,:2]+(p[:,:2]-eyes[:,:2])*eyes[:,2:]/(eyes[:,2:]-p[:,2:])
b,c,e=solve(g,eyes,ts,np.ones(len(ts))*1e4)
assert max(abs(b-[41,22,8,-5,8,3]))<.1 and np.linalg.eigvalsh(c).min()>0
assert np.allclose(align(ts,1.002*ts-.5548),[-.5548,1.002],atol=.0001)
a={'H0':[0,1],'H00':[14,1]};d={'H00':[0,1],'H0':[14,1]}
t=[a,d,a];r=[dict(segment=i) for i in [0,0,0]];ctx=[dict(line=list(a))]*3
assert swaps(t,r,ctx)[0][1]['H0']=='H00'
r[2]['segment']=1;assert not any(swaps(t,r,ctx)[0])
print('Known trajectory, covariance, time, identity exclusivity and cut tests pass')
