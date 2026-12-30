import torch as T,numpy as np,json,time,torch.nn as nn
from torch.nn import functional as F
T.manual_seed(24);T.set_num_threads(3);dev='mps' if T.backends.mps.is_available() else 'cpu'
for task in [0,1]:
 start=time.monotonic();meta=json.load(open(f'manifests/y{task}.json'));N=len(meta)
 X=T.tensor(np.load(f'audit/x{task}.npy')).permute(0,3,1,2).float()/127.5-1
 K=48 if task else 3
 Y=T.zeros((N,K+4,32,56))
 for i,(s,path,labels,_) in enumerate(meta):
  for j,a in enumerate(labels):
   if task:
    x,y,v=a
    if v!=2:continue
    k=j
   else:
    c,l,u,r,d=a
    if c<1 or c>9:continue
    x=(l+r)/2;y=(u+d)/2;k=0 if c>=3 else c
   h,w=min(int(32*y),31),min(int(56*x),55)
   Y[i,k,h,w]=1
   if not task and k==0:Y[i,K:,h,w]=T.tensor([56*x-w,32*y-h,(r-l)*10,(d-u)*3])
 print(task,dev,Y[:,:K].sum(),flush=True)
 X=X.to(dev);Y=Y.to(dev)
 blocks=[];ch=3
 for i,b in enumerate([16,24,32,32,32,32]):
  blocks.extend([nn.Conv2d(ch,b,3,2 if i<2 else 1,padding=1 if i<4 else 2,dilation=1 if i<4 else 2),nn.BatchNorm2d(b),nn.ReLU()]);ch=b
 net=nn.Sequential(*blocks,nn.Conv2d(ch,K+4,1)).to(dev)
 opt=T.optim.AdamW(net.parameters(),lr=.003)
 train=T.tensor([i for i,r in enumerate(meta) if r[0]=='train'])
 history=[]
 for epoch in range(16):
  losses=[]
  for b in train[T.randperm(len(train))].split(12):
   opt.zero_grad();z=net(X[b]);y=Y[b];a=z[:,:K];t=y[:,:K];p=a.sigmoid()
   loss=((1-p)**2*t*F.softplus(-a)+.012*p**2*(1-t)*F.softplus(a)).sum()/t.sum().clamp_min(1)
   if not task:loss=loss+((z[:,K:]-y[:,K:]).abs()*t[:,:1]).sum()/t[:,0].sum().clamp_min(1)
   loss.backward();opt.step();losses.append(loss.detach())
  history.append(T.stack(losses).mean().item());print(task,epoch,history[-1],flush=True)
 net.eval()
 with T.no_grad():z=T.cat([net(x).cpu() for x in X.split(12)])
 T.save(net.cpu().state_dict(),f'weights/pixels{task}.pt')
 np.savez_compressed(f'results/pixels{task}.npz',output=z.numpy().astype('float16'),history=history,seconds=time.monotonic()-start,device=dev)
