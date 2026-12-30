"""Post-lock development-only forced track crossings with visible returns."""
from filter18 import *
out={}
x,j,*_=fixture(120,554)
for k in range(2,6):
 z=x.clone()
 ids=t.arange(k).repeat(len(x),1)
 for i in range(k):
  z[:,:,i,0]=t.linspace(58,84,40) if i%2 else t.linspace(84,58,40)
  z[:,:,i,1]=23+i*1.5
  z[:,:,i+5]=z[:,:,i]+t.tensor([3.,0.])
 assert ((z[:,0,0,0]-z[:,0,1,0])*(z[:,-1,0,0]-z[:,-1,1,0])<0).all()
 y=z.clone();y[:,8:32,:k]=0
 p,_,_,_=joint(y,ids,None,True)
 out[str(k)]=metrics_id(p[:,8:32],z[:,8:32,:k])
 assert t.isfinite(p).all()
save('cross',out);print(out)
