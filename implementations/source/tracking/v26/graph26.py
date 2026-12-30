import torch as th,torch.nn as nn
from run25 import *
th.set_num_threads(2)
class Graph(nn.Module):
 def __init__(self):
  super().__init__()
  self.inp=nn.Linear(12,24)
  self.att=nn.TransformerEncoderLayer(24,3,48,dropout=0,batch_first=True)
  self.head=nn.Linear(24,4)
 def forward(self,x,mask):
  h=self.att(self.inp(x),src_key_padding_mask=mask)
  return self.head(h)
def build(u,r):
 f,g,phase,cam,ids,tok,v,pred=pickle.load(open('derived/'+u+'.pkl','rb'))
 t=tracks(r);X=np.zeros((100,10,12));M=np.ones((100,10),bool);Z=np.zeros((100,10,3,2))
 for i,row in enumerate(t):
  for j,(n,p) in enumerate(row.items()):
   a=np.array(p);x,d,c=f[i,n];vel=v[i,n]
   def rel(side):
    b=[q-a for k,q in row.items() if k!=n and (k[0]==n[0])==side]
    return min(b,key=lambda h:h@h) if b else np.zeros(2)
   l,h=rel(True),rel(False)
   ok=lambda k:0<=k<100 and tok.get((k,n))==tok[i,n]
   smooth=(np.add(t[i-1][n],t[i+1][n])*.5-a) if ok(i-1) and ok(i+1) else np.zeros(2)
   Z[i,j]=[smooth,vel,h]
   X[i,j]=[np.linalg.norm(l)/20,np.linalg.norm(h)/20,np.linalg.norm(vel)/15,np.linalg.norm(smooth)/4,vel@h/200,vel@l/200,l@h/400,phase[i]*5,x[3],x[-1],ok(i-1),ok(i+1)]
   M[i,j]=False
 return np.nan_to_num(X).clip(-4,4),M,Z
def tensors(*a):return [th.from_numpy(x).float() if x.dtype!=bool else th.from_numpy(x) for x in a]
