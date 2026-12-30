from graph26 import *
th.manual_seed(26)
Y=[];G=[];A=[];D=read('fixture')['data'];hist=[]
for u,r in sorted(sequences().items()):
 X,M,Z=build(u,r);tr=tracks(r);L=D[u]['labels'];y=np.zeros((100,10,5))
 for i,row in enumerate(tr):
  for j,(n,p) in enumerate(row.items()):
   if i>=98 or not L[i+2] or n not in L[i+2]['true']:continue
   e=np.subtract(L[i+2]['true'][n],p);w=Z[i,j,1]
   y[i,j]=[1,np.linalg.norm(e)<=5,*e,np.linalg.norm(e)<8 and w@w>9]
 A.append((X,M,Z));Y.append(y);G.extend([fold(u)]*100)
X,M,Z,Y=tensors(*map(np.concatenate,zip(*A)),np.concatenate(Y))
for k in range(3):
 net=Graph();opt=th.optim.AdamW(net.parameters(),lr=.002)
 ix=th.where((th.tensor(G)!=k)&(~M).any(1))[0]
 for ep in range(6):
  ls=[]
  for b in ix[th.randperm(len(ix))].split(128):
   x=X[b].clone();m=M[b];z=Z[b];y=Y[b];mask=(th.rand(m.shape)<.25)&~m
   x[:,:,1][mask]=0
   a,d,c,h=net(x,m).unbind(-1)
   shift=.3*a.sigmoid()[...,None]*z[:,:,0]+.12*d.tanh()[...,None]*z[:,:,1]
   err=th.nn.functional.smooth_l1_loss(shift,y[:,:,2:4],reduction='none').mean(-1)
   loss=(err*y[:,:,4]).sum()/y[:,:,4].sum().clamp_min(1)+th.nn.functional.binary_cross_entropy_with_logits(c,y[:,:,1],weight=y[:,:,0])+((h-X[b,:,1]).square()*mask).mean()
   opt.zero_grad();loss.backward();opt.step();ls.append(loss.item())
  hist.append([k,ep,len(ix),float(np.mean(ls))]);print(hist[-1],flush=True)
 th.save(net.state_dict(),f'weights/g26_{k}.pt')
json.dump(hist,open('results/training26.json','w'))
