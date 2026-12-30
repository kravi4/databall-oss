from cue23 import *
from run22 import propose
from robust23 import Robust,torch
import pickle
def prep():
 base=sequences();pr=read('priors');ctx=read('context')
 net=Robust();net.load_state_dict(torch.load('weights/robust.pt',weights_only=True));net.eval()
 for u,r in sorted(base.items()):
  feat,_,gaps,phase,cam,links,groups,toks,ocr=visual(u,r,pr[u])
  tr=tracks(r);_,pred=propose(tr,ctx[u],r,gaps,np.zeros(9),net)
  ids={};stats={}
  for tok,items in groups.items():
   jj=np.array([k for i,k in items]);v=ocr[jj]
   votes=np.log1p(20*v[:,:101]*(1-v[:,101:]))
   ids[tok]=(np.array([i for i,k in items]),votes)
  for i,n in feat:
   t=toks[i,n];v=np.zeros(2)
   if toks.get((i-1,n))==t and toks.get((i+1,n))==t:
    v=(tr[i+1][n]-tr[i-1][n])*2.5
    if np.linalg.norm(v)>28:v*=0
   stats[i,n]=v
  with open('derived/'+u+'.pkl','wb') as f:pickle.dump((feat,gaps,phase,cam,ids,toks,stats,pred),f)
  print(u,flush=True)
if __name__=='__main__':prep()
