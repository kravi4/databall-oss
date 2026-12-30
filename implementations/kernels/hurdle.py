"""Extracted by train_extract.py. See adjacent source citations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
t=torch

from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler

# source/veteran/skills_v8/rotation.py:36
def hurdle(t, h, cols):
    scaler = StandardScaler()
    x = scaler.fit_transform(t[cols].fillna(0)).clip(-4, 4)
    z = scaler.transform(h[cols].fillna(0)).clip(-4, 4)
    y = t.actual.to_numpy()
    p = LogisticRegression(C=0.2, max_iter=400).fit(x, y > 0).predict_proba(z)[:, 1]
    mu = Ridge(alpha=0.1 * len(t)).fit(x[y > 0], y[y > 0]).predict(z).clip(0, 48)
    return p * mu, p
