import torch as t,torch.nn as nn,numpy as np,json,time,csv
from torch.nn import functional as F
t.manual_seed(26);t.set_num_threads(3)
dev='mps' if t.backends.mps.is_available() else 'cpu'
m=json.load(open('manifests/y0.json'));x=t.tensor(np.load('audit/high0.npy')).permute(0,3,1,2).float()/127.5-1
y=t.zeros((len(m),3,160,224));start=time.monotonic()
for i,(_,_,a,_) in enumerate(m):
 for k,l,u,r,d in a:
  if k not in range(1,10):continue
  j=min(k,3)-1
  y[i,j,min(159,int(160*(d if j==2 else (u+d)/2))),min(223,int(224*(l+r)/2))]=1
X=x.to(dev);Y=F.max_pool2d(y,5,1,2).to(dev)
net=nn.Sequential(nn.Conv2d(3,24,5,stride=4,padding=2),nn.BatchNorm2d(24),nn.SiLU(),nn.Conv2d(24,32,3,padding=1),nn.BatchNorm2d(32),nn.SiLU(),nn.Conv2d(32,32,3,padding=2,dilation=2),nn.BatchNorm2d(32),nn.SiLU(),nn.Conv2d(32,12,1),nn.PixelShuffle(2)).to(dev)
net.load_state_dict(t.load("weights/fine25.pt",map_location=dev))
opt=t.optim.AdamW(net.parameters(),lr=.0005)
train=t.tensor([i for i,a in enumerate(m) if a[0]=='train']);hist=[]
for ep in range(10):
 losses=[]
 for b in train[t.randperm(len(train))].split(6):
  opt.zero_grad();xx=X[b];v=Y[b];flip=bool(t.rand(())<.5);xx=xx.flip(3) if flip else xx;v=v.flip(3) if flip else v;z=net(xx*(.8+.4*t.rand(()).item()));p=z.sigmoid()
  loss=(((1-p)**2*v*F.softplus(-z)+.002*p**2*(1-v)*F.softplus(z)).mul((v.amax((2,3),keepdim=True)>0).float()).sum((0,2,3))/v.sum((0,2,3)).clamp_min(1)).mean()
  loss.backward();opt.step();losses.append(loss.detach())
 hist.append(t.stack(losses).mean().item());print(ep,hist[-1],flush=True)
net.eval()
with t.no_grad():p=t.cat([net(b).cpu().sigmoid() for b in X.split(6)])
t.save(net.cpu().state_dict(),'weights/fine26.pt')
np.savez_compressed('results/fine26.npz',p=p.numpy().astype('float16'),history=hist,seconds=time.monotonic()-start,device=dev)
from scipy.optimize import linear_sum_assignment
peaks=(F.max_pool2d(p,5,1,2)==p)
out=[]
for j,k in enumerate(['ball','number_region','box_base']):
 calls=[]
 for i,(s,*_) in enumerate(m):
  v=t.nonzero(peaks[i,j]);a=p[i,j][peaks[i,j]];order=a.argsort(descending=True)[:1 if not j else 12];v=v[order].numpy();a=a[order].numpy()
  d=np.linalg.norm((v[:,None]-t.nonzero(y[i,j]).numpy()[None])/[160,224],axis=2)
  calls.append((s,a,d))
 def score(split,q):
  n=m0=h=0
  for s,a,d in calls:
   if s!=split:continue
   u=d[a>=q];n+=u.shape[1];m0+=len(u);h+=int((u[linear_sum_assignment(u+100*(u>.04))]<=.04).sum())
  return dict(task=k,split=split,threshold=q,targets=n,calls=m0,correct=h,f1=2*h/(m0+n))
 c=max([score('cal',q/100) for q in range(100)],key=lambda a:a['f1']);out.extend([c,score('test',c['threshold'])])
with open('results/fine26.csv','w') as f:
 w=csv.DictWriter(f,out[0]);w.writeheader();w.writerows(out)
