"""Cross-series distillation. Labels are frozen teacher masks on actual broadcast images."""
from links import *
import os,time,torch
from torch import nn
from torch.nn import functional as F
D=Path(os.environ['D']);torch.manual_seed(20);torch.set_num_threads(3)
def group(u):return 0 if u.startswith('00215') else 1 if u.startswith('00225') else 2
def patches(u):
 a=np.load(D/(u+'.patch.npz'));x=torch.from_numpy(a['x']).permute(0,3,1,2).float()/255
 return x,a['ix'],a['labels'][:,0].astype(int),np.unpackbits(a['mask'],axis=1).reshape(-1,48,24)
def contact(y):
 yy,xx=np.indices((48,24));w=y*(yy>28)*np.exp((yy-47)/1.85)
 z=w.sum((1,2)).clip(1e-6)
 px=(w*xx).sum((1,2))/z
 py=(y*yy).max((1,2))
 return np.c_[px,py]
def fit(x,y):
 m=nn.Sequential(nn.Conv2d(5,10,3,padding=1),nn.ReLU(),nn.Conv2d(10,12,3,padding=2,dilation=2),nn.ReLU(),nn.Conv2d(12,8,3,padding=3,dilation=3),nn.ReLU(),nn.Conv2d(8,1,1))
 optim=torch.optim.AdamW(m.parameters(),lr=.006)
 for ep in range(6):
  for ix in torch.randperm(len(y)).split(96):
   s=m(x[ix])[:,0];a=y[ix];w=s.sigmoid()
   loss=F.binary_cross_entropy_with_logits(s,a)+1-((2*(w*a).sum((1,2))+1)/((w+a).sum((1,2))+1)).mean()
   optim.zero_grad();loss.backward();optim.step()
 return m.eval()
def coord(x):
 g=torch.stack(torch.meshgrid(torch.linspace(-1,1,48),torch.linspace(-1,1,24),indexing='ij'))
 return torch.cat((x,g.expand(len(x),2,48,24)),1)
def run():
 ids=sorted(c['id'] for c in json.load(open('inputs/manifest.json')))
 data={}
 for u in [u for g in ['0021500581','0022500888','0042500402'] for u in [a for a in ids if a.startswith(g)][:6]]:
  while not Path('measurements/'+u+'.json').exists():time.sleep(2)
  x,ix,k,y=patches(u);data[u]=(coord(x[k]),torch.Tensor(y))
 rows=[];nets={}
 for hold in range(3):
  train=[a for u,a in data.items() if group(u)!=hold]
  x,y=[torch.cat(v) for v in zip(*train)];m=fit(x,y)
  torch.save(m.state_dict(),f'weights/segment{hold}.pt')
  nets[hold]=m
  print('trained',hold,flush=True)
 todo=set(ids)
 while todo:
  for u in sorted(todo):
   if not Path('measurements/'+u+'.json').exists():continue
   todo.remove(u);hold=group(u);m=nets[hold];train=[a for v,a in data.items() if group(v)!=hold]
   x,ix,k,truth=patches(u)
   with torch.no_grad():pred=torch.cat([m(z) for z in coord(x).split(96)]).sigmoid().numpy()[:,0]
   b=pred>.5;feet=contact(b);valid=(feet[:,1]>=30)&(b.mean((1,2))>.095)&(b.mean((1,2))<.85)
   px=ix[:,2:4]+(feet+.5)*(ix[:,4:6]-ix[:,2:4])/[24,48]
   quality=np.abs(pred-.5).mean((1,2))*2
   np.savez_compressed('measurements/'+u+'.npz',ix=ix,px=px,quality=quality*valid,mask=np.packbits(b.reshape(len(ix),-1),axis=1))
   if len(k):
    iou=(b[k]&truth).sum((1,2))/(b[k]|truth).sum((1,2)).clip(1)
    y=contact(truth);q=(y[:,1]>=30)&valid[k];target=ix[k,2:4]+(y+.5)*(ix[k,4:6]-ix[k,2:4])/[24,48]
    rows.append(dict(clip=u,fold=hold,train=len(train),train_masks=sum(len(a[1]) for a in train),n=len(k),iou=iou.mean(),eligible=int(q.sum()),base=np.linalg.norm(ix[k,6:8]-target,axis=1)[q].sum(),model=np.linalg.norm(px[k]-target,axis=1)[q].sum()))
  time.sleep(1)
 dump('segmentation',rows)
if __name__=='__main__':run()
