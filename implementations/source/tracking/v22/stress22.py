"""Transfer and uncertainty diagnostics after inference. Compare every supported real gap."""
from run22 import *
from verify20 import rows
def main():
 data=np.load('weights/examples.npz');pred=np.load('weights/test1.npz');idx=pred['idx'];names=data['game'][idx]
 err=pred['error'];linear=np.linalg.norm(data['y'][idx],axis=1)
 out=[]
 for label,base in [('linear',linear),('cubic',data['alt'][idx,1]),('self',np.load('weights/test0.npz')['error'])]:
  assert np.array_equal(np.load('weights/test0.npz')['idx'],idx)
  diff=err-base
  g=np.array([[diff[names==k].sum(),sum(names==k)] for k in np.unique(names)])
  sample=g[np.random.default_rng(22).integers(len(g),size=(10000,len(g)))].sum(1)
  lo,hi=np.quantile(sample[:,0]/sample[:,1],[.025,.975])
  out.append(dict(comparator=label,n=len(names),games=len(g),delta=diff.mean(),gain=1-err.mean()/base.mean(),low=lo,high=hi))
 dump('optical_uncertainty',out)
 seq=sequences();pr=read('priors');ctx=read('context');lab=read('fixture')['data']
 net=Graph();net.load_state_dict(torch.load('weights/graph1.pt',weights_only=True));net.eval()
 out=[];intervals=[];counts=Counter()
 for u,r in sorted(seq.items()):
  tr=tracks(r);_,_,gaps,*_=visual(u,r,pr[u])
  g=np.load(f'weights/f2_{fold(u)}.npy')
  fills,candidates=propose(tr,ctx[u],r,gaps,g,net)
  counts['candidates']+=len(candidates)
  for i,n,prob,y in candidates:
   l=lab[u]['labels'][i+2] if i<98 else None
   if not l or n not in l['true']:continue
   x,a,b,t=gaps[i,n];line=tr[a][n]*(1-t)+tr[b][n]*t
   target=l['true'][n]
   intervals.append(dict(clip=u,frame=i,player=n,missing=b-a-1,score=prob,issued=int((i,n) in fills),linear=math.dist(target,line),graph=math.dist(target,y)))
 dump('real_gaps',intervals)
 for k in ['all','issued','short','long']:
  z=[r for r in intervals if k=='all' or (k=='issued' and r['issued']) or (k=='short' and r['missing']<=3) or (k=='long' and r['missing']>3)]
  if z:
   out.append(dict(subset=k,n=len(z),games=len({r['clip'][:10] for r in z}),linear_mean=np.mean([r['linear'] for r in z]),graph_mean=np.mean([r['graph'] for r in z]),linear_hits=sum(r['linear']<=5 for r in z),graph_hits=sum(r['graph']<=5 for r in z)))
 dump('transfer',out)
if __name__=='__main__':main()
