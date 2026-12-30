"""Extracted by train_extract.py. See adjacent source citations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
t=torch

import math

# source/tracking/v19/motion19.py:78
def predict(m, z):
    a = m(z[:, :14])
    u = z[:, 9:10]
    return a[:, :2] * (4 * u * (1 - u)) * z[:, 8:9] * 10, a[:, 2].clamp(-2, 4).exp()

# source/tracking/v22/graph22.py:8
def inputs(a,b,v,w,seconds,u,left,right,same):
 line=a+(b-a)*u
 feat=np.r_[(line-[47,25])/[47,25],(b-a)/seconds/20,v/20,w/20,seconds/10,u]
 z=np.zeros((9,6))
 if len(left):
  z[:len(left)]=np.c_[(left-a)/30,(right-b)/30,same,np.ones(len(same))][:9]
 return np.nan_to_num(np.r_[feat,z.ravel()],nan=0.).astype('f'),line

# source/tracking/v22/graph22.py:44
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

# source/tracking/v22/graph22.py:57
def loss(y,m,s,p):
 return -(p-2*s.log()-math.log(2*math.pi)-((m-y[:,None])**2).sum(2)/(2*s*s)).logsumexp(1)

# source/tracking/v23/robust23.py:2
class Robust(Graph):
 def forward(self,x):
  m,s,p=super().forward(x)
  return m,s+.45,p
