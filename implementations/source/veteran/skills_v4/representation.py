"""Fit and align player embeddings using historical seasons only."""

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA, FactorAnalysis, NMF
from sklearn.cross_decomposition import PLSRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .state import DIM, BOX, TRACK, require

EMBED = ["pca", "factor", "nmf", "multiview", "autoencoder", "supervised"]
PRIORS = ["age_prior", "box_prior", "tracking_prior", "skill_prior"] + EMBED


def features(g):
    x = g[DIM + TRACK].copy()
    age = g.age.fillna(26)
    x["age"] = (age - 27) / 6
    x["aging"] = x.age**2
    x["injury"] = np.log1p(g.injury)
    x["experience"] = np.log1p(g.exposure)
    x["missing_age"] = g.age.isna().astype(float)
    x["missing_tracking"] = g.drives.isna().astype(float)
    return x


def encode(name, x, y, t):
    if name == "multiview":
        # Directions of maximal covariance between box and credit/tracking views.
        u, _, v = np.linalg.svd(x[:, :7].T @ x[:, 7:17], full_matrices=False)
        return np.column_stack([t[:, :7] @ u[:, :3], t[:, 7:17] @ v[:3].T])
    if name == "autoencoder":
        model = MLPRegressor(
            hidden_layer_sizes=(6,),
            activation="tanh",
            alpha=1,
            random_state=4180,
            max_iter=400,
            tol=0.001,
            early_stopping=True,
        ).fit(x, x)
        return np.tanh(t @ model.coefs_[0] + model.intercepts_[0])
    if name == "nmf":
        model = NMF(
            n_components=6, init="nndsvda", max_iter=800, tol=0.002, random_state=4180
        ).fit(x + 4)
        return model.transform(t + 4)
    if name == "supervised":
        return PLSRegression(n_components=4, scale=False).fit(x, y).transform(t)
    model = (
        PCA(6, svd_solver="full")
        if name == "pca"
        else FactorAnalysis(n_components=6, random_state=4180, tol=0.1)
    )
    return model.fit(x).transform(t)


def learn(train, predict):
    a, b = features(train), features(predict)
    med = a.median().fillna(0.0)
    z = (
        StandardScaler()
        .fit(a.fillna(med))
        .transform(pd.concat([a, b]).fillna(med))
        .clip(-4, 4)
    )
    y = train[["off", "def"]].to_numpy()
    n = len(a)
    out = {}
    latent = {}
    groups = {
        "age_prior": ["age", "aging", "experience", "missing_age"],
        "box_prior": BOX,
        "tracking_prior": BOX + TRACK + ["missing_tracking"],
        "skill_prior": list(a.columns),
    }
    for m in PRIORS:
        f = (
            z[:, a.columns.get_indexer(groups[m])]
            if m in groups
            else encode(m, z[:n], y, z)
        )
        if m in EMBED:
            latent[m] = f[n:]
        f = StandardScaler().fit(f[:n]).transform(f).clip(-5, 5)
        out[m] = Ridge(alpha=0.12 * n).fit(f[:n], y).predict(f[n:]).clip(-5, 5)
        require(np.isfinite(out[m]).all(), "invalid projection")
    return out, latent
