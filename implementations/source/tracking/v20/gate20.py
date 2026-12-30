"""Learn hit reliability under controlled optical endpoint corruption. Never load paired broadcast evaluation labels."""
from links import *
import os
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
D=Path(os.environ['D'])
rng=np.random.default_rng(20)
def features(a,b,c,d,T,u):
 v=(b-a)/.4;w=(d-c)/.4;z=(c-b)/T
 norm=lambda p:np.linalg.norm(p,axis=-1)
 return [T, u*(1-u),norm(c-b),norm(z),norm(v),norm(w),norm(v-w),norm(z-v),norm(z-w),norm(c-b-v*T),norm(c-b-w*T),norm(z-(v+w)/2)*T]
def sample(p):
 rows=json.load(gzip.open(p));out=[]
 for i in rng.choice(np.arange(2,len(rows)-128),12000,replace=False):
  k=int(rng.choice([1,2,3,5,8,10,15,25,50,75,120]));j=i+k+1;h=rng.integers(i+1,j);u=(h-i)/(j-i);T=(j-i)*.2
  if rows[i-2][0]!=rows[j+2][0] or abs(rows[i][1]-rows[j][1]-T*1000)>350 or abs(rows[j][2]-rows[i][2]-T*1000)>350 or not rows[i][1]>rows[h][1]>rows[j][1]:continue
  ids=sorted(set.intersection(*[set(rows[t][3]) for t in [i-2,i,h,j,j+2]]))
  if len(ids)<3:continue
  n=rng.choice(ids);others=[m for m in ids if m!=n and rows[j][3][m][2]==rows[j][3][n][2]]
  if not others:continue
  swap=rng.random()<.25;sig=rng.choice([.8,1.5,3,5]);m=min(others,key=lambda m:math.dist(rows[j][3][m][:2],rows[j][3][n][:2])) if swap else n
  a,b,c,d=np.array([rows[t][3][name][:2] for name,t in [(n,i-2),(n,i),(m,j),(m,j+2)]])+rng.normal(0,sig,(4,2))
  y=rows[h][3][n][:2];bridge=b+u*(c-b);speed=b+(b-a)*u*T/.4
  out.append([*features(a,b,c,d,T,u),k,sig,swap,math.dist(y,bridge),math.dist(y,speed),math.dist(y,b)])
 return np.array(out)
def train():
 paths=sorted(D.glob('*.traj.gz'));assert len(paths)==8
 parts=[sample(p) for p in paths];train=np.vstack(parts[:-2]);cal,test=parts[-2:]
 X=lambda x:np.log1p(x[:,:12]);Y=lambda x:x[:,-3]<=5
 mu=X(train).mean(0);std=X(train).std(0)
 model=LogisticRegression(C=.5,max_iter=800).fit((X(train)-mu)/std,Y(train))
 z=lambda x:model.decision_function((X(x)-mu)/std)
 platt=LogisticRegression().fit(z(cal)[:,None],Y(cal))
 w=model.coef_[0]*platt.coef_[0,0];b=model.intercept_[0]*platt.coef_[0,0]+platt.intercept_[0]
 np.savez('weights/gate20.npz',mu=mu,std=std,w=w,b=b)
 p=expit((X(test)-mu)/std@w+b)
 out=[]
 for k in [0,1,2,3,5,8,10,15,25,50,75,120]:
  for cut in [0,.5,.8,.95]:
   ix=((test[:,12]==k) if k else np.ones(len(p),bool))&(p>=cut)
   a=test[ix]
   out.append(dict(mask=k,threshold=cut,n=len(a),correct=int(sum(Y(a))),mean_p=p[ix].mean() if len(a) else '',brier=np.mean((p[ix]-Y(a))**2) if len(a) else '',hold=int(sum(a[:,-1]<=5)),velocity=int(sum(a[:,-2]<=5))))
 dump('gate',out);print([len(a) for a in parts]);print(out[:4])
if __name__=='__main__':train()
