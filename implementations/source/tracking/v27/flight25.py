"""Conditional height inference on cached image rays. No scoring data."""
from run25 import *
from geometry21 import warp
def solve(ground,eyes,ts,weight):
 # A ray intersects height z at g + z*(eye_xy-g)/eye_z. Apply constant planar velocity.
 u=(eyes[:,:2]-ground)/eyes[:,2,None]
 n=len(ts);M=np.zeros((n,2,6));M[:,0,0]=1;M[:,1,1]=1;M[:,0,2]=ts;M[:,1,3]=ts;M[:,:,4]=-u;M[:,:,5]=-u*ts[:,None]
 y=ground-u*16.087*ts[:,None]**2
 R=np.diag(1/np.array([100,100,35,35,5,22])**2);w=weight.repeat(2);M=M.reshape(-1,6)
 cov=np.linalg.inv((M.T*w)@M+R)
 theta=cov@((M.T*w)@y.ravel()+R@[47,25,0,0,6,0])
 return theta,cov,float(np.mean((M@theta-y.ravel())**2)**.5)
def main():
 pri=read('priors');out=[]
 for u,pr in sorted(pri.items()):
  rays={}
  for ix,x,y,q,*_ in np.load('obs/'+u+'.npz')['ball']:
   i=int(ix);h=pr[i]['H'];e=pr[i]['eye']
   if q<.08 or not e or not h or e[2]<15 or (i in rays and rays[i][2]>=q):continue
   g=warp(np.array(h),[[x,y]])[0]
   if np.all(np.isfinite(g)):rays[i]=(g,e,q)
  for i in rays:
   idx=sorted(j for j in rays if abs(j-i)<=3 and not any(p['cut'] for p in pr[min(i,j)+1:max(i,j)+1]))
   if len(idx)<4:continue
   g,e,w=map(np.asarray,zip(*(rays[j] for j in idx)))
   b,c,r=solve(g,e,(np.array(idx)-i)/5,w)
   if not (0<=b[4]<25 and 0<=b[0]<=94 and 0<=b[1]<=50):continue
   out.append(dict(clip=u,i=i,x=b[0],y=b[1],z=b[4],vz=b[5],sd_z=c[4,4]**.5,error=r,accepted=int(r<2 and c[4,4]**.5<4)))
 if out:dump('flight25',out)
if __name__=='__main__':main()
