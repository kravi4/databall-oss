from model19 import *
x,j,_=read14('val')
x=x[:160];j=j[:160]
def pred(x):return estimate(observed(x,j,0)[0],j,['all'])['all']
p=pred(x)
out={}
for i in [0,1]:
 z=x.clone();z[...,i]=[94,50][i]-z[...,i]
 a=pred(z);a[...,i]=[94,50][i]-a[...,i]
 out[str(i)]=float(dist(p-a).max())
assert max(out.values())<.001,out
save('mirror',out);print(out)
