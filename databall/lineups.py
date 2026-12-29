"""Validated lineup data and regularized adjusted plus-minus."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import cg

LINEUPS = "o1 o2 o3 o4 o5 d1 d2 d3 d4 d5".split()
COLUMNS = ["game", "possession", "home", *LINEUPS, "scorer", "pts"]


def validate(frame):
    """Require one identifiable offense and a single credited scorer per row."""
    if list(frame.columns) != COLUMNS or frame.empty or frame.isna().any().any():
        raise ValueError("Expected a complete nonempty possession table")
    if not all(pd.api.types.is_integer_dtype(t) and not pd.api.types.is_bool_dtype(t)
               for t in frame.dtypes):
        raise ValueError("Use integer identifiers and counts")
    if (frame[["game", "possession", *LINEUPS]] <= 0).any().any():
        raise ValueError("IDs must be positive")
    if frame.duplicated(["game", "possession"]).any():
        raise ValueError("Duplicate possession")
    if not frame.home.isin([0, 1]).all() or (frame.pts < 0).any():
        raise ValueError("Invalid side or score")
    if (np.diff(np.sort(frame[LINEUPS].values, axis=1), axis=1) == 0).any():
        raise ValueError("Expected ten distinct players")
    present = frame[LINEUPS[:5]].eq(frame.scorer, axis=0).any(axis=1)
    if not ((present & (frame.pts > 0)) | ((frame.scorer == 0) & (frame.pts == 0))).all():
        raise ValueError("Scoring must belong to the offense, with zero for empty trips")


def rapm(frame, penalty=2500.0):
    """Fit player effects in points per 100 with a free intercept and home effect."""
    validate(frame)
    if not np.isfinite(penalty) or penalty <= 0 or frame.home.nunique() < 2:
        raise ValueError("Use a positive penalty and both home and away possessions")
    frame = frame.copy()
    frame["n"] = 1
    ids, idx = np.unique(frame[LINEUPS].to_numpy().ravel(), return_inverse=True)
    k = len(ids)
    idx = idx.reshape(-1, 10)
    idx[:, 5:] += k
    n = frame.n.to_numpy(float)
    home = frame.home.to_numpy(float)
    cols = np.column_stack([idx, np.full(len(n), 2 * k), np.full(len(n), 2 * k + 1)])
    values = np.column_stack(
        [np.ones((len(n), 5)), -np.ones((len(n), 5)), np.ones(len(n)), home]
    )
    x = csr_matrix(
        (values.ravel(), cols.ravel(), np.arange(0, 12 * len(n) + 1, 12)),
        shape=(len(n), 2 * k + 2),
    )
    gram = x.T @ x.multiply(n[:, None]) + diags([penalty] * (2 * k) + [0.0, 0.0])
    rhs = x.T @ (100 * frame.pts.to_numpy(float))
    beta, status = cg(gram, rhs, M=diags(1 / gram.diagonal()), rtol=1e-10)
    if status != 0:
        raise ArithmeticError(status)
    return pd.DataFrame(
        dict(
            off=beta[:k],
            defense=beta[k : 2 * k],
            exposure=gram.diagonal()[: 2 * k].reshape(2, k).sum(axis=0) - 2 * penalty,
        ),
        index=pd.Index(ids, name="player_id"),
    )
