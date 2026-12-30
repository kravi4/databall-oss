"""Independent review operators. No labels are filled automatically."""

import numpy as np
from scipy.special import softmax


def iou(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0])) / (
        max(a[1], b[1]) - min(a[0], b[0])
    )


def consensus(labels, k):
    x = np.asarray(labels)
    if x.ndim != 2 or x.shape[1] < 2 or (x >= k).any() or (x < -1).any():
        raise ValueError("reviews")
    Y = np.eye(k + 1)[x][:, :, :k]
    count = Y.sum(1) + 0.1
    p = count / count.sum(1, keepdims=True)
    for _ in range(100):
        confusion = np.einsum("nk,nrl->rkl", p, Y) + 1 + np.eye(k)
        confusion /= confusion.sum(2, keepdims=True)
        q = softmax(
            np.log(p.mean(0)) + np.einsum("nrl,rkl->nk", Y, np.log(confusion)), axis=1
        )
        if np.max(abs(q - p)) < 1e-7:
            break
        p = q
    return q, confusion


def kappa(a, b):
    labels = np.union1d(a, b)
    q = sum(np.mean(a == k) * np.mean(b == k) for k in labels)
    return (np.mean(a == b) - q) / (1 - q) if q < 1 else np.nan
