"""Diagnostic reset by camera segment. Archived planar pseudo-measurements only."""
from features21 import *
from geometry21 import warp
import torch
torch.set_num_threads(2)
def project3(points,axes,t,logf,distortion):
 e=torch.nn.functional.normalize(axes[:,0],dim=1)
 a=axes[:,1];v=torch.nn.functional.normalize(a-(a*e).sum(1,keepdim=True)*e,dim=1)
 R=torch.stack([e,v,torch.linalg.cross(e,v)],2)
 X=points@R.transpose(1,2)+t[:,None]
 z=X[:,:,2:].clamp(min=1.)
 u=X[:,:,:2]/z
 return (u*(1+distortion[:,None,None]*u.square().sum(2,keepdim=True)))*logf.exp()[:,None,None]+points.new_tensor([320,180]),R
def camera():
 torch.manual_seed(22)
 prior=read('priors');seq=sequences();K=np.array([[850,0,320],[0,850,180],[0,0,1]])
 tags=[];target=[];grid=[];axes=[];trans=[];links=[];areas=[]
 for u,p in sorted(prior.items()):
  for i,r in enumerate(p):
   if r['H'] is None:continue
   h=np.array(r['H']);a=np.linalg.inv(K)@np.linalg.inv(h)
   px=np.array([[x,y] for x in [100,240,400,540] for y in [120,185,250]])
   floor=warp(h,px)
   if np.abs(floor).max()>160:continue
   norm=2/(np.linalg.norm(a[:,0])+np.linalg.norm(a[:,1]));a*=norm*np.sign(a[2]@np.r_[floor.mean(0),1])
   links.append(bool(i and tags and tags[-1]==(u,i-1) and seq[u][i-1]['segment']==seq[u][i]['segment']))
   tags.append((u,i));axes.append(a[:,:2].T);trans.append(a[:,2]);target.append(px);grid.append(np.c_[floor,np.zeros(len(px))])
 def t(x):return torch.tensor(np.asarray(x),dtype=torch.float64)
 N=len(tags);x=t(grid);y=t(target);adj=t(links[1:]);axis=t(axes).requires_grad_();pos=t(trans).requires_grad_()
 f=torch.full((N,),math.log(850.),dtype=torch.float64,requires_grad=True);d=torch.zeros_like(f,requires_grad=True)
 opt=torch.optim.Adam([{'params':[axis,f,d],'lr':.003},{'params':[pos],'lr':.08}])
 hist=[]
 for iteration in range(101):
  if iteration==70:
   for group in opt.param_groups:group['lr']*=.2
  proj,R=project3(x,axis,pos,f,d)
  center=-(R.transpose(1,2)@pos[:,:,None]).squeeze(2)
  error=(proj-y).square().sum(2)
  loss=torch.sqrt(1+error).mean()+.01*(adj*(center.diff(dim=0)**2).sum(1).clamp(max=100)).mean()+.08*(f-math.log(850.)).square().mean()+d.square().mean()
  hist.append(dict(step=iteration,loss=loss.item(),median_pixel=torch.sqrt(error.detach()).median().item()))
  if iteration<100:
   opt.zero_grad();loss.backward();opt.step()
 dump('pinhole',hist)
 out=[]
 for row in csv.DictReader(open('inputs/manual.csv')):
  u=row['clip'];i=int(row['index']);k=tags.index((u,i));land=row['landmark']
  pt=[47,25] if land=='center' else [19 if land.startswith('left') else 75,17 if land.endswith('far') else 33]
  pix=np.array([float(row['x']),float(row['y'])])*([640/856,360/480] if u.startswith('00225') else [1,1])
  a=(pix-[320,180])/f[k].exp().item();b=a
  for _ in range(6):b=a/(1+d[k].item()*sum(b*b))
  plane=np.c_[R.detach()[k,:,:2].numpy(),pos.detach()[k].numpy()]
  w=warp(np.linalg.inv(plane),[b])[0]
  out.append(dict(clip=u,i=i,prior=math.dist(warp(np.array(prior[u][i]['H']),[pix])[0],pt),physical=math.dist(w,pt),f=f[k].exp().item()))
 dump('manual_camera',out)
 np.savez_compressed('weights/pinhole.npz',keys=np.array([f'{u}-{i}' for u,i in tags]),rotation=R.detach().numpy(),translation=pos.detach().numpy(),f=f.exp().detach().numpy(),distortion=d.detach().numpy())
if __name__=='__main__':camera()
