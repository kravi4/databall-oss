"""Local translation head and robust temporal regularization of the archived projective camera path."""
from vision19 import court
from links import *
from sklearn.neural_network import MLPRegressor
from scipy.ndimage import distance_transform_edt
from scipy.linalg import solve_banded
import os,time
D=Path(os.environ['D'])
grid=np.array([(x,y) for x in np.arange(-2,2.1,.5) for y in np.arange(-2,2.1,.5)])
def learn():
 rng=np.random.default_rng(20);n=15000;xy=rng.uniform(-2,2,(n,2));scale=rng.uniform(.3,1.2,(n,1,2))
 cost=np.linalg.norm((grid-xy[:,None])/scale,axis=2);data=np.exp(-cost)+rng.normal(0,.07,cost.shape)
 data[rng.random(data.shape)<.15]=0
 m=MLPRegressor(hidden_layer_sizes=(40,20),random_state=20,early_stopping=True,max_iter=90).fit(data[:-1500],xy[:-1500])
 print('synthetic validation feet',np.linalg.norm(m.predict(data[-1500:])-xy[-1500:],axis=1).mean(),flush=True)
 np.savez('weights/camera20.npz',*m.coefs_,*m.intercepts_)
 return m
def smooth(z,segments):
 v=z[:,:2].copy();w=z[:,2]
 link=np.r_[0,np.diff(segments)==0].astype(float)*.65
 for _ in range(4):
  a=w/np.maximum(1,np.linalg.norm(v-z[:,:2],axis=1)/.5)
  v=solve_banded((1,1),np.stack([-link,a+.25+link+np.r_[link[1:],0],-np.r_[link[1:],0]]),a[:,None]*z[:,:2])
 return v
def camera(m,pr,e,seg):
 pts=court()[::4];p=(pts[None]-grid[:,None]).reshape(-1,2)
 cost=np.zeros((100,len(grid)));stats=np.zeros((100,4))
 for i,row in enumerate(pr):
  if row['H'] is None:continue
  h=np.linalg.inv(row['H']);z=p@h[:2,:2].T+h[:2,2]
  z/=(p@h[2,:2]+h[2,2])[:,None];z=z.reshape(len(grid),-1,2)
  ok=((z[:,:,0]>3)&(z[:,:,0]<636)&(z[:,:,1]>24)&(z[:,:,1]<281)).all(0)
  if ok.sum()<12:continue
  x,y=z[:,ok].round().astype(int).transpose(2,0,1)
  dist=distance_transform_edt(1-e[i]);score=np.exp(-dist[y,x]/2.2).mean(1)
  cost[i]=np.exp(18*(score-score.max()));stats[i,2]=np.clip((score.max()-.12)*5,0,1);stats[i,3]=score[40]
 stats[:,:2]=m.predict(cost).clip(-2,2)
 stats[stats[:,2]==0,:2]=0
 return np.c_[smooth(stats,seg),stats]
if __name__=='__main__':
 m=learn();pr=read('priors');old=json.load(gzip.open('baseline/predictions.json.gz'))['v17']
 for step in range(2200):
  todo=[u for u in pr if not Path('measurements/'+u+'.npy').exists()]
  if not todo:break
  for u in todo:
   if not Path('measurements/'+u+'.json').exists():continue
   e=np.unpackbits(np.load(D/(u+'.patch.npz'))['edges'],axis=1).reshape(-1,360,640)
   c=camera(m,pr[u],e,[r['segment'] for r in old[u]])
   np.save('measurements/'+u+'.npy',c);print(u,flush=True)
  time.sleep(1)
