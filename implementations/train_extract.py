"""Generate importable numerical kernels from reviewed batch source, omitting job setup."""

import argparse, ast, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
A = ROOT / "source"
PACK = ROOT / "kernels"
recipes = {
    "blend": [("foundation/sprint22/fit22", "fit blend")],
    "generate": [("foundation/sprint23/learn23", "mlp Gen")],
    "lineup": [
        ("veteran/skills_v4/state", "BOX CREDIT DIM"),
        ("veteran/skills_v5/data", "SKILLS"),
        (
            "veteran/skills_v5/model",
            "INDEX CHANNELS pair Lineup table baseline features load train",
        ),
    ],
    "hurdle": [("veteran/skills_v8/rotation", "hurdle")],
    "choice": [("veteran/intelligence/choice", "FIELDS fit")],
    "posterior": [("basketball_intelligence/bi21/fit", "fit")],
    "gap": [
        ("tracking/v19/motion19", "predict"),
        ("tracking/v22/graph22", "inputs Graph loss"),
        ("tracking/v23/robust23", "Robust"),
    ],
    "shape": [("tracking/v26/graph26", "Graph")],
    "jepa": [
        ("foundation/sprint10/pilot", "controls anchor Encoder Net diagnostics train")
    ],
    "relation": [("foundation/sprint11/model", "at features Rel logdensity")],
    "temporal": [
        ("foundation/sprint12/assignment", "velocity"),
        ("foundation/sprint12/follow", "design Temporal"),
        ("foundation/sprint13/model13", "ridge shift"),
        ("foundation/sprint13/paths", "center home perms canonical"),
        ("foundation/sprint14/expert", "encode Expert"),
        ("foundation/sprint15/train15", "Net"),
        ("foundation/sprint16/learn16", "Intent"),
    ],
    "world": [
        ("foundation/sprint17/fit17", "mlp decode World"),
        ("foundation/sprint18/fit18", "features React"),
        ("foundation/sprint19/model19", "dist geometry Graph"),
        ("foundation/sprint20/learn20", "inputs bound Memory"),
        ("foundation/sprint21/identity21", "Rank"),
    ],
    "recovery": [
        ("foundation/sprint25/model25", "phi"),
        ("foundation/sprint26/learn", "features Net"),
        ("foundation/sprint33/learn33", "network prob fit"),
    ],
    "camera": [("foundation/sprint34/fit34", "fit")],
}
PRE = {
    "gap": "import math",
    "camera": "OUT=None",
    "lineup": "OUT=None\nimport pandas as pd\nfrom replay_stats import require",
    "hurdle": "from sklearn.linear_model import LogisticRegression,Ridge\nfrom sklearn.preprocessing import StandardScaler",
    "choice": "from scipy.optimize import minimize\nfrom scipy.special import logsumexp,softmax",
    "posterior": "import pandas as pd\nfrom scipy.special import ndtr\nfrom scipy.optimize import minimize",
    "jepa": "O=None\nimport time,copy",
    "temporal": "import itertools",
    "recovery": "def norm(x): return np.linalg.norm(x,axis=-1)",
}


def render(name):
    blocks = [
        '"""Extracted by train_extract.py. See adjacent source citations."""',
        "import torch\nfrom torch import nn\nfrom torch.nn import functional as F\nimport numpy as np\nt=torch",
        PRE.get(name, ""),
    ]
    hashes = {
        p: h
        for h, p in [
            x.split("  ", 1) for x in (ROOT / "SHA256SUMS").read_text().splitlines()
        ]
    }
    for stem, items in recipes[name]:
        p = A / (stem + ".py")
        key = p.relative_to(ROOT).as_posix()
        if hashlib.sha256(p.read_bytes()).hexdigest() != hashes[key]:
            raise ValueError(key)
        txt = p.read_text()
        nodes = ast.parse(txt).body
        for item in items.split():
            (n,) = [
                x
                for x in nodes
                if getattr(x, "name", None) == item
                or isinstance(x, ast.Assign)
                and ast.unparse(x.targets[0]) == item
            ]
            body = ast.get_source_segment(txt, n)
            if name == "temporal" and item in ("Net", "Intent"):
                body = "\n".join(
                    line
                    for line in body.splitlines()
                    if ".load_state_dict(" not in line
                )
            if name == "camera":
                body = body.replace('"evidence/" + name', "str(OUT / name)")
            blocks.append(f"# {key}:{n.lineno}\n" + body)
    return "\n\n".join(blocks).rstrip() + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name in recipes:
        p = PACK / (name + ".py")
        code = render(name)
        if args.write:
            PACK.mkdir(exist_ok=True)
            p.write_text(code)
        if p.read_text() != code:
            raise SystemExit(f"Source mismatch in {p}")
