"""Extracted by train_extract.py. See adjacent source citations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
t=torch

from scipy.optimize import minimize
from scipy.special import logsumexp,softmax

# source/veteran/intelligence/choice.py:11
FIELDS = "strength star_share boards creation veteran_fit youth_fit summer_strength seller_strength need_ast need_reb gap activity links".split()

# source/veteran/intelligence/choice.py:14
def fit(past):
    X = past[FIELDS].to_numpy(float).reshape(-1, 29, len(FIELDS))
    if len(X) == 0:
        return np.zeros(len(FIELDS))
    X = X - X.mean(1, keepdims=True)
    scale = X.std(axis=(0, 1)).clip(0.0001)
    X /= scale
    labels = past.chosen.to_numpy().reshape(-1, 29)

    def loss(b):
        logits = X @ b
        val = logsumexp(logits, axis=1).sum() - (logits * labels).sum() + 10 * (b @ b)
        grad = (
            X.reshape(-1, len(b)).T @ (softmax(logits, axis=1) - labels).ravel()
            + 20 * b
        )
        return val, grad

    result = minimize(loss, np.zeros(len(FIELDS)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x / scale
