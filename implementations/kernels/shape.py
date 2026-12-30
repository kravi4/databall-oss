"""Extracted by train_extract.py. See adjacent source citations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
t=torch



# source/tracking/v26/graph26.py:4
class Graph(nn.Module):
 def __init__(self):
  super().__init__()
  self.inp=nn.Linear(12,24)
  self.att=nn.TransformerEncoderLayer(24,3,48,dropout=0,batch_first=True)
  self.head=nn.Linear(24,4)
 def forward(self,x,mask):
  h=self.att(self.inp(x),src_key_padding_mask=mask)
  return self.head(h)
