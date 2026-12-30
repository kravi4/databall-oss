"""Post-lock diagnostic on independent development only."""
from filter18 import *
x,j,*_=fixture(300,189)
perm=t.tensor([2,3,4,0,1,5,6,7,8,9,10])
out={}
for label,xx,jj in [('ordered',x,j),('permuted',x[:,:,perm],perm.argsort()[j])]:
 y=observed(xx,jj,0)[0]
 p=ensemble(*features(y,jj),'adaptive')[0]
 out[label]=agg(score(p,xx,jj)[None])
save('stress',out);print(out)
