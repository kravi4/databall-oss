"""Extracted by train_extract.py. See adjacent source citations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
t=torch

OUT=None

# source/foundation/sprint34/fit34.py:10
def fit(x, y, name, epochs):
    import torch
    import torch.nn as nn

    torch.manual_seed(347)
    torch.set_num_threads(1)
    x = x.astype("f")
    mu = x.mean(0)
    sd = x.std(0).clip(0.0001)
    xx = torch.from_numpy(((x - mu) / sd).clip(-5, 5))
    yy = torch.from_numpy(y.astype("f"))
    camera = name == "lens"
    if camera:
        center = y.mean(0).astype("f")
        scale = y.std(0).clip(0.005).astype("f")
        yy = (yy - torch.tensor(center)) / torch.tensor(scale)
    else:
        center = np.zeros(8, "f")
        scale = np.ones(8, "f")
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 96),
        nn.ReLU(),
        nn.Linear(96, 64),
        nn.ReLU(),
        nn.Linear(64, len(center)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for epoch in range(epochs):
        if epoch == epochs - 4:
            opt.param_groups[0]["lr"] = 0.0007
        for ix in torch.randperm(len(xx)).split(2048):
            z = net(xx[ix])
            a = yy[ix]
            if camera:
                loss = nn.functional.smooth_l1_loss(z, a, beta=0.15)
            else:
                ok = a[:, 0] < 5
                loss = nn.functional.cross_entropy(
                    z[:, :6], a[:, 0].long()
                ) + 0.4 * nn.functional.smooth_l1_loss(z[ok, 6:], a[ok, 1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 4 == 0:
            print(name, epoch, len(x), float(loss.detach()), flush=True)
    np.savez(
        str(OUT / name),
        mu,
        sd,
        center,
        scale,
        *[p.detach().numpy() for p in net.parameters()],
    )
