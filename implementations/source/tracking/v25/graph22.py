"""Conditional missing-point model. All positions in feet. No target inside the graph."""
from links import *
import torch,time
from torch import nn
torch.set_num_threads(2)
torch.manual_seed(22)
lengths=[1,2,3,5,10,15,25,50]
def inputs(a,b,v,w,seconds,u,left,right,same):
 line=a+(b-a)*u
 feat=np.r_[(line-[47,25])/[47,25],(b-a)/seconds/20,v/20,w/20,seconds/10,u]
 z=np.zeros((9,6))
 if len(left):
  z[:len(left)]=np.c_[(left-a)/30,(right-b)/30,same,np.ones(len(same))][:9]
 return np.nan_to_num(np.r_[feat,z.ravel()],nan=0.).astype('f'),line
def examples():
 rng=np.random.default_rng(22);meta=[];X=[];Y=[];games=[];lens=[];modes=[];alt=[]
 for r in csv.DictReader(open('optical/split.csv')):
  if r['split'] not in ['train','test','cal']:continue
  g=r['game'];p=Path('optical/'+g+'.npz');start=len(X)
  if p.exists():
   data=np.load(p);xy=data['xy'];times=data['time']
   for a,clock in zip(xy,times):
    for L in lengths:
     i=2;j=L+3
     if not np.isfinite(clock[j+2,1]):continue
     valid=np.isfinite(a[:j+3]).all(axis=(0,2))
     period=(clock[j,1]-clock[i,1])/1000
     if abs(period/(j-i)-.2)>.04:continue
     options=np.flatnonzero(valid)
     if not len(options):continue
     for n in rng.choice(options,min(len(options),2),replace=False):
      other=np.flatnonzero(np.isfinite(a[[i,j]]).all((0,2))&(np.arange(10)!=n))
      k=int(rng.integers(i+1,j))
      u=(clock[k,1]-clock[i,1])/1000/period
      v=(a[i,n]-a[0,n])*1000/(clock[i,1]-clock[0,1])
      w=(a[j+2,n]-a[j,n])*1000/(clock[j+2,1]-clock[j,1])
      x,line=inputs(a[i,n],a[j,n],v,w,period,u,a[i,other],a[j,other],(other<5)==(n<5))
      cubic=(2*u**3-3*u**2+1)*a[i,n]+(u**3-2*u**2+u)*period*v+(-2*u**3+3*u**2)*a[j,n]+(u**3-u**2)*period*w
      alt.append([np.linalg.norm(a[k,n]-a[i,n]-v*period*u),np.linalg.norm(a[k,n]-cubic)])
      X.append(x);Y.append(a[k,n]-line);games.append(g);modes.append(r['split']);lens.append(L)
  meta.append(dict(game=g,source=r['source'],split=r['split'],examples=len(X)-start,extracted=int(p.exists())))
 dump('optical_games',meta)
 np.savez_compressed('weights/examples.npz',x=X,y=Y,game=games,split=modes,L=lens,alt=alt)
class Graph(nn.Module):
 def __init__(self,graph=True):
  super().__init__();self.graph=graph
  self.edge=nn.Sequential(nn.Linear(5,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU())
  self.mlp=nn.Sequential(nn.Linear(26,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,8))
 def forward(self,x):
  n=x[:,10:].reshape(-1,9,6);msg=self.edge(n[:,:,:5])*n[:,:,5:]
  pool=msg.sum(1)/3 if self.graph else torch.zeros_like(msg[:,0])
  a=self.mlp(torch.cat([x[:,:10],pool],1)).reshape(-1,2,4)
  scale=(.2+x[:,8:9]*10)*((x[:,9:10]*(1-x[:,9:10]))*4).sqrt()
  mu=a[:,:,:2]*scale[:,:,None]
  s=nn.functional.softplus(a[:,:,2])*scale+.05
  return mu,s,a[:,:,3].log_softmax(1)
def loss(y,m,s,p):
 return -(p-2*s.log()-math.log(2*math.pi)-((m-y[:,None])**2).sum(2)/(2*s*s)).logsumexp(1)
def fit():
 data=np.load('weights/examples.npz');x=torch.tensor(data['x']).float();y=torch.tensor(data['y']).float()
 tr,cal,te=[np.flatnonzero(data['split']==k) for k in ['train','cal','test']]
 assert not set(data['game'][tr])&set(data['game'][te])
 trace=[];out=[];L=data['L'][te];src=np.array([s[3:5] for s in data['game'][te]])
 for use in [False,True]:
  net=Graph(use);opt=torch.optim.AdamW(net.parameters(),lr=.004);best=1e6
  for epoch in range(18):
   net.train()
   for ix in torch.tensor(tr)[torch.randperm(len(tr))].split(512):
    l=loss(y[ix],*net(x[ix])).mean();opt.zero_grad();l.backward()
    nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
   with torch.no_grad():
    nll=loss(y[cal],*net(x[cal])).mean().item()
    trace.append(dict(graph=use,epoch=epoch,nll=nll))
    if nll<best:
     best=nll;torch.save(net.state_dict(),f'weights/graph{int(use)}.pt')
  net.load_state_dict(torch.load(f'weights/graph{int(use)}.pt',weights_only=True));net.eval()
  with torch.no_grad():
   m,s,p=net(x[te]);center=(p.exp()[:,:,None]*m).sum(1)
   def sample():
    k=torch.multinomial(p.exp(),48,True)
    return m.gather(1,k[:,:,None].expand(-1,-1,2))+s.gather(1,k)[:,:,None]*torch.randn(len(te),48,2)
   a,b=sample(),sample();norm=lambda t:t.norm(dim=-1)
   energy=(norm(a-y[te,None])-.5*norm(a-b)).mean(1)
   rad=norm(a-center[:,None]).quantile(.9,dim=1);err=norm(center-y[te]);base=norm(y[te]);nll=loss(y[te],m,s,p)
   np.savez_compressed(f'weights/test{int(use)}.npz',idx=te,m=m,s=s,p=p,energy=energy,radius=rad,error=err)
   for source in ['all','15','25']:
    for duration in [0]+lengths:
     ix=np.flatnonzero(((src==source)|(source=='all'))&((L==duration)|(duration==0)))
     if not len(ix):continue
     out.append(dict(model='graph' if use else 'self',source=source,missing=duration,n=len(ix),games=len(set(data['game'][te[ix]])),mae=err[ix].mean().item(),linear=base[ix].mean().item(),velocity=data['alt'][te[ix],0].mean(),cubic=data['alt'][te[ix],1].mean(),rmse=err[ix].square().mean().sqrt().item(),hit=(err[ix]<=5).float().mean().item(),nll=nll[ix].mean().item(),energy=energy[ix].mean().item(),coverage=(err[ix]<=rad[ix]).float().mean().item(),radius=rad[ix].mean().item()))
 dump('motion',out);dump('epochs',trace)
if __name__=='__main__':
 examples();fit()
