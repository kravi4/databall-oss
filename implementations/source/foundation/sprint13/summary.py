from pathlib import Path
import json, numpy as np

e = Path("evidence")
a, b, s = [json.load(open(e / (p + ".json"))) for p in ["panel3", "panel4", "stress"]]
for z in [a, b, s]:
    for k, v in z.items():
        if len(v) == 7:
            print(k, " ".join(f"{x:.3f}" for x in v))
    if "prob" in z:
        print(np.mean(z["prob"], 0))
        print("tactics", np.mean(z["tactics"], 0).round(3))
        print("seeds", np.array(z["each"])[:, [0, 4]])
