"""Local net-rating study on future packages. Only timestamped precomputed inputs accepted."""

import json
import time
import numpy as np
import pandas as pd
from veteran.validation.shadow import ledger, lock
from veteran.validation.snapshot import uid, require
from .state import OUT
from .benchmark import B
from .forecast import VARIANTS


def freeze(key):
    g = pd.read_parquet(B / "cases/net_rating__strict_subset.parquet")
    study = dict(
        target="net_rating",
        panel="strict_subset",
        mode="shadow_only",
        threshold=0.005,
        baseline="rapm",
        through=int(g.label_at.max().timestamp()),
    )
    models = {}
    for variant in ["emb_pca", "emb_supervised", "joint", "dynamic_rapm"]:
        features = VARIANTS[variant]
        x = g.loc[g[features].notna().any(axis=1) & ~g.released]
        center = x[features].mean()
        sd = x[features].std()
        z = ((x[features] - center) / sd).clip(-4, 4).fillna(0).to_numpy()
        coef = np.linalg.solve(
            z.T @ z + np.eye(len(features)) * len(x), z.T @ (x.actual - x.rapm)
        )
        models[variant] = dict(
            fields=features, center=center.tolist(), sd=sd.tolist(), coef=coef.tolist()
        )
    db = ledger(OUT / "shadow.sqlite")
    try:
        study_id = lock(db, key, study, models)
    finally:
        db.close()
    (B / "shadow.json").write_text(
        json.dumps(dict(id=study_id, vintage=key, plan=study, model=models), indent=2)
    )


def record(db, study, package, known, cutoff, features):
    row = db.execute(
        "select plan,model,stamp from locked where id=?", (study,)
    ).fetchone()
    require(row is not None, "unknown study")
    plan, methods, stamp = json.loads(row[0]), json.loads(row[1]), row[2]
    now = int(time.time())
    require(
        isinstance(package, str)
        and package.strip()
        and isinstance(cutoff, int)
        and isinstance(known, int)
        and 0 < known <= now < cutoff
        and now >= max(stamp, plan["through"]),
        "invalid clock",
    )
    fields = {k for m in methods.values() for k in m["fields"]} | {"rapm"}
    require(
        set(features) == fields
        and np.isfinite(features["rapm"])
        and all(v is None or np.isfinite(v) for v in features.values()),
        "field contract",
    )
    predictions = {"rapm": float(features["rapm"])}
    for name, model in methods.items():
        x = np.array([features[k] for k in model["fields"]], float)
        z = np.nan_to_num(((x - model["center"]) / model["sd"]).clip(-4, 4))
        predictions[name] = float(features["rapm"] + z @ model["coef"])
    payload = json.dumps(
        dict(features=features, known=known, predictions=predictions), sort_keys=True
    )
    receipt = uid([study, package, now, cutoff, payload])
    with db:
        db.execute(
            "insert into package values (?,?,?,?,?,?)",
            (study, package, now, cutoff, payload, receipt),
        )
    return receipt


def resolve(db, receipt, available, actual):
    row = db.execute(
        "select cutoff from package where receipt=?", (receipt,)
    ).fetchone()
    now = int(time.time())
    require(
        row is not None and row[0] < available <= now and np.isfinite(actual),
        "invalid outcome",
    )
    with db:
        db.execute(
            "insert into outcome values (?,?,?)",
            (receipt, now, json.dumps(dict(available=available, actual=actual))),
        )
