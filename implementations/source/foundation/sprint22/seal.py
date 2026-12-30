import os,numpy as np,json,hashlib
from pathlib import Path
def generate():
 n=1200
 r=np.arange(n)
 u=np.stack([np.random.default_rng(i).random(600) for i in range(322000,323200)])
 order=lambda i:u[:,i:i+5].argsort(1)
 o,d,m=map(order,(0,5,10))
 def pick(x,i):return x[r[:,None],i]
 def cap(x,v):return x*np.minimum(1,v/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8))
 home=np.array([[61,25],[74,7],[84,9],[84,41],[74,43]])+u[:,15:25].reshape(n,5,2)*5-2.5
 limit=1.65+1.48*u[:,25:35,None]
 bias=1.9+1.9*u[:,35:40,None]
 plays=[]
 for h in range(50,530,80):
  a=u[:,h:h+80]
  call=1+(a[:,0]*4).astype(int)
  start=13+(a[:,1]*8).astype(int)
  stop=start+13+(a[:,2]*7).astype(int)
  p=home+5*a[:,3:13].reshape(n,5,2)-2.5
  b=pick(p,m)+[2,0]
  v=np.zeros_like(p);w=v.copy()
  way=pick(home,order(h+13))
  rim=np.array([89,25])
  frames=[];labels=[]
  for i in range(49):
   # bent cutting lanes and a stationary screen followed by a slip
   f=np.clip((i-4-9*a[:,18:23,None])/28,0,1)
   arc=np.sin(np.pi*f)
   goal=home+f*(way-home)+arc*(rim-home)*.38+arc*(a[:,23:33].reshape(n,5,2)-.5)*15
   screen=(i>=start-6)&(i<start+1)
   goal[screen,1]=p[screen,0]+[2,-1]
   goal[:,2,1]+=7*np.sin(i*.24+a[:,34]*6)
   v=cap(.53*v+.19*(goal-p),limit[:,:5])
   p=np.clip(p+v,[1,1],[93,49])
   ball=p[:,[0,2,4,1,3][i//10]]
   active=(i>=start)&(i<stop)
   idx=m.copy()
   switch=active&(call==1)
   idx[switch,:2]=idx[switch,:2][:,::-1]
   trap=active&(call==2)
   idx[trap,3]=idx[trap,1]
   rot=active&(call==3)
   for t in [0,7]:
    mask=rot&(i>=start+t)
    idx[mask]=np.roll(idx[mask],-1,1)
   q=pick(p,idx)
   target=q+cap(rim-q,bias)
   help=active&(call==4)
   target[help,2]=.65*ball[help]+.35*rim
   fake=(i>=start-4)&(i<start)
   target[fake,4]=.55*target[fake,4]+.45*ball[fake]
   w=cap(.42*w+.39*(target-b),limit[:,5:])
   b=np.clip(b+w,[1,1],[93,49])
   lab=pick(o.argsort(1),idx);lab[help,2]=5
   labels.append(pick(lab,d))
   frames.append(np.concatenate([pick(p,o),pick(b,d),ball[:,None]],1))
  plays.append(np.stack(frames,1).astype('f'))
 x=np.stack(plays,1)
 x[u[:,540]<.5,...,0]=94-x[u[:,540]<.5,...,0]
 ids=order(550)+5*(u[:,555:556]<.5)
 assert np.isfinite(x).all() and (x>=0).all() and (x<=[94,50]).all()
 assert np.linalg.norm(np.diff(x[:,:,:,:10],axis=2),axis=-1).max()<3.14
 assert len({i.tobytes() for i in x.reshape(-1,49,11,2)})==7200
 return dict(x=x[:,-1,8:48],pre=x[:,-1,:8],hist=x[:,:5,8:48],end=x[:,-1,48],edge=np.stack(labels,1)[:,8:48],call=call,ids=ids,roster=100000+r[:,None]*10+np.c_[o,d+5])
if __name__=='__main__':
 z=generate()
 assert all(np.array_equal(z[k],v) for k,v in generate().items())
 f=Path(os.environ['O'])/'J.npz'
 with f.open('xb') as out:np.savez(out,**z)
 f.chmod(0o400)
 Path('evidence/seal.json').write_text(json.dumps(dict(sha=hashlib.sha256(f.read_bytes()).hexdigest(),rosters=1200,plays=7200)))
