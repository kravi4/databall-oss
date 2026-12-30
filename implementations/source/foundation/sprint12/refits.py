from common import *
import model, runpy

model.W = W / "refit11"
model.W.mkdir(exist_ok=True)
runpy.run_path(str(Path("../sprint11/refit.py")))
d = model.prepare()
out = [model.fit(d, k, s) for k in ["D", "ABCDEF"] for s in seeds]
dump("oldfits", out)
