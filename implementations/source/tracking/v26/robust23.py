from graph22 import *
class Robust(Graph):
 def forward(self,x):
  m,s,p=super().forward(x)
  return m,s+.45,p
def corrupt(z,y,kind):
 z=z.clone();l=len(z);u=z[:,9:10];h=z[:,8:9]*10
 a=torch.randn(l,2);b=torch.randn(l,2);c=torch.randn(l,2)
 if kind=='mixed':
  c*=1.25;a*=.75;b*=.75
  right=torch.rand(l)<.14;left=torch.rand(l)<.14
  for mask,v in [(right,b),(left,a)]:
   v[mask]+=torch.randn_like(v[mask])*12
  z[:,4:8]+=torch.randn(l,4)*.14
 elif kind=='camera':a*=0;b*=0;c*=3
 elif kind=='swap':a*=0;c*=0;b*=15
 elif kind=='clean':return z,y
 else:raise ValueError
 shift=c+a*(1-u)+b*u
 z[:,:2]+=shift/torch.tensor([47,25]);z[:,2:4]+=(b-a)/h/20
 e=z[:,10:].reshape(l,9,6);e[:,:,:2]-=a[:,None]/30;e[:,:,2:4]-=b[:,None]/30
 return z,y-shift
def fit23():
 torch.manual_seed(23);d=np.load('weights/examples.npz')
 x=torch.tensor(d['x']).float();y=torch.tensor(d['y']).float();split=d['split']
 tr,cal,test=[torch.tensor(np.flatnonzero(split==k)) for k in ['train','cal','test']]
 z,t=corrupt(x[cal],y[cal],'mixed')
 net=Robust();net.load_state_dict(torch.load('weights/graph1.pt',weights_only=True))
 opt=torch.optim.AdamW(net.parameters(),lr=.002);trace=[];best=np.inf
 for ep in range(10):
  for ix in tr[torch.randperm(len(tr))].split(1024):
   a,b=corrupt(x[ix],y[ix],'mixed');opt.zero_grad();v=loss(b,*net(a)).mean();v.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
  with torch.no_grad():
   n=loss(t,*net(z)).mean().item();trace.append(dict(epoch=ep,cal_nll=n));print(ep,n,flush=True)
   if n<best:torch.save(net.state_dict(),'weights/robust.pt');best=n
 dump('training23',trace);original=Graph();original.load_state_dict(torch.load('weights/graph1.pt',weights_only=True))
 net.load_state_dict(torch.load('weights/robust.pt',weights_only=True));out=[]
 with torch.no_grad():
  for kind in ['clean','mixed','camera','swap']:
   a,b=corrupt(x[test],y[test],kind)
   for k,model in [('linear',None),('v22',original),('v23',net)]:
    e=b;ll=''
    if model:
     m,s,p=model(a);e=e-(p.exp()[:,:,None]*m).sum(1);ll=float(loss(b,m,s,p).mean())
    err=e.norm(dim=1).numpy()
    for dur in [0,*lengths]:
     q=err if not dur else err[d['L'][test.numpy()]==dur]
     out.append(dict(kind=kind,model=k,duration=dur,n=len(q),mae=q.mean(),rmse=np.mean(q**2)**.5,hit=np.mean(q<=5),p95=np.quantile(q,.95),nll=ll if not dur else ''))
 dump('stress23',out)
if __name__=='__main__':fit23()
