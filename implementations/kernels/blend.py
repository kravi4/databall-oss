"""Extracted by train_extract.py. See adjacent source citations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
t=torch



# source/foundation/sprint22/fit22.py:37
def fit(X, a):
    x = t.tensor(X)
    truth = t.tensor(a)
    result = {}
    for arm in ["mse", "peak", "threshold", "full"]:
        ws = []
        for seed in [17, 27, 41]:
            t.manual_seed(seed)
            logits = t.randn(3, dtype=x.dtype, requires_grad=True)
            opt = t.optim.Adam([logits], lr=0.13)
            for _ in range(65):
                p = (x * logits.softmax(0)[None, :, None, None, None]).sum(1)
                e = t.linalg.vector_norm(p - truth, dim=-1).flatten(1)
                loss = e.square().mean()
                if arm in ("peak", "full"):
                    loss += t.logsumexp(2 * e, 1).mean() / 2
                if arm in ("threshold", "full"):
                    loss += 25 * t.sigmoid(2 * (e.amax(1) - 5)).mean()
                if arm == "full":
                    loss += 0.3 * e.topk(e.shape[1] // 10, 1).values.mean()
                    if a.shape[2] == 2:
                        loss += (
                            (
                                1
                                + e
                                - t.linalg.vector_norm(
                                    p - truth.flip(2), dim=-1
                                ).flatten(1)
                            )
                            .relu()
                            .mean()
                        )
                opt.zero_grad()
                loss.backward()
                opt.step()
            ws.append(logits.detach().softmax(0).tolist())
        result[arm] = ws
    return result

# source/foundation/sprint22/fit22.py:77
def blend(x, w):
    return np.einsum("nbtki,b->ntki", x, np.mean(w, 0))
