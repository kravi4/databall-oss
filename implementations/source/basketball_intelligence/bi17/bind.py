from eligibility import sha
from pathlib import Path
paths=[s.split('  ')[1] for s in Path('evidence/plan1.sha256').read_text().splitlines()]+['current.json','study.py','sample.sql','contrast.sql','rights.md','../../datasets/README.md','analyze.py']
Path('plan.sha256').open('x').write(''.join(sha(k)+'  '+k+'\n' for k in paths))
