import json, subprocess, os, time, re
from pathlib import Path

D = Path(os.environ["D"])
p = subprocess.Popen(
    [str(D / "clock")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
)
for tick in range(2300):
    for c in Path("cache").glob("*.json"):
        dst = c.with_suffix(".ocr")
        if dst.exists():
            continue
        out = {}
        for key in json.load(open(c))["data"]:
            if (
                int(key) % 5
                or int(key) not in (-150, -100, -50, -25, -10, -5, 100, 125)
                and not (0 <= int(key) < 100)
            ):
                continue
            src = D / (c.stem + "-" + key + ".png")
            print(src, file=p.stdin, flush=True)
            line = p.stdout.readline()
            if not line:
                raise RuntimeError(c)
            out[key] = [s for s in json.loads(line) if any(i.isdigit() for i in s)]
        dst.write_text(json.dumps(out))
        print(c, len(out), flush=True)
    if len(list(Path("cache").glob("*.ocr"))) == 84:
        break
    time.sleep(2)
p.stdin.close()
p.wait()
