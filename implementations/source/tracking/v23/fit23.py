from cue23 import *
import pickle
def data(u):return pickle.load(open('derived/'+u+'.pkl','rb'))
def train():
 labs=read('fixture')['data'];prior=read('priors');ground=[];cases=[];camera=[];hist=[];errors=[]
 for q in csv.DictReader(open('inputs/manual.csv')):
  u=q['clip'];i=int(q['index']);k=q['landmark']
  y=[47,25] if k=='center' else [19 if k.startswith('left') else 75,17 if k.endswith('far') else 33]
  p=np.array([float(q['x']),float(q['y'])])*([640/856,360/480] if fold(u)==1 else 1)
  camera.append((fold(u),u,i,y-warp(np.array(prior[u][i]['H']),[p])[0]))
 for u,r in sorted(sequences().items()):
  f,g,phase,cam,ids,toks,v,pred=data(u);tr=tracks(r);L=labs[u]['labels']
  def truth(i,n):return L[i+2]['true'].get(n) if i<98 and L[i+2] else None
  for (i,n),(x,d,c) in f.items():
   if truth(i,n) is None:continue
   e=truth(i,n)-tr[i][n];errors.append((fold(u),u,i,n,*e))
   if np.linalg.norm(e)<=8:ground.append((fold(u),x,v[i,n],e-d))
  for i,n,_,pos in pred:
   if truth(i,n) is None:continue
   x,a,b,t=g[i,n];p=tr[a][n];q=tr[b][n];h=(b-a)/5
   t0=(p-tr[a-2][n])/.4;t1=(tr[b+2][n]-q)/.4
   cubic=p+(3*t*t-2*t**3)*(q-p)+h*t*(1-t)*((1-t)*t0-t*t1)
   cases.append((fold(u),u,i,n,x,math.dist(pos,truth(i,n)),math.dist(cubic,truth(i,n)),math.dist(p+t*h*t0,truth(i,n))))
 out=[];camera_test=[]
 old={(r['clip'],int(r['frame']),r['player']):r for r in csv.DictReader(open('control/real_gaps.csv'))}
 assert len(old)==len(cases)==528
 for j in range(3):
  X,V,Y=map(np.array,zip(*[r[1:] for r in ground if r[0]!=j]))
  a=0
  for _ in range(10):
   wt=1/np.maximum(1,np.linalg.norm(Y-a*V,axis=1)/2)
   a=np.clip(np.sum(wt[:,None]*V*Y)/(500+np.sum(wt[:,None]*V**2)),-.25,.25)
  mask=(X[:,3]>.25)|(X[:,-1]>.45);X=X[mask];Y=Y[mask]-a*V[mask]
  W=np.zeros((X.shape[1],2))
  for _ in range(8):
   w=1/np.maximum(1,np.linalg.norm(X@W-Y,axis=1)/2)
   W=np.linalg.solve((X.T*w)@X+90*np.eye(X.shape[1]),(X.T*w)@Y)
  bias=np.clip(np.median([e for k,u,i,e in camera if k!=j],axis=0),-1,1)*.5
  for k,u,i,e in camera:
   if k==j:camera_test.append(dict(group=k,index=i,before=np.linalg.norm(e),after=np.linalg.norm(e-bias)))
  xx,yy=map(np.array,zip(*[(r[4],int(r[5]<=5)) for r in cases if r[0]!=j]))
  w=fitlog(xx,yy)
  np.savez('weights/fold%d.npz'%j,dt=a,foot=W,bias=bias,gate=w)
  hist.append(dict(group=j,velocity_train=len(V),ground_train=len(X),gap_train=len(xx),dt=a,bias_x=bias[0],bias_y=bias[1]))
  for k,u,i,n,x,err,cub,vel in cases:
   if k==j:
    row=old[u,i,n];out.append(dict(clip=u,i=i,n=n,group=k,linear=row['linear'],cubic=cub,velocity=vel,v22=row['graph'],v23=err,prob=expit(x@w)))
 dump('real23',out);dump('folds',hist);dump('landmarks',camera_test)
 np.savez_compressed('weights/residuals.npz',group=[a[0] for a in errors],xy=[a[-2:] for a in errors])
if __name__=='__main__':train()
