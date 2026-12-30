import json
from pathlib import Path
D=json.load(open('results/native.json'))
s=Path('motion.html').read_text().replace('DATASET',json.dumps(D))
Path('motion-review.html').write_text(s)
