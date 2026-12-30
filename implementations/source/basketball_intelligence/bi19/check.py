import csv,json,re,hashlib
from pathlib import Path
for file in ['README.md','analyst.md']:
 for p in re.findall(r'\]\(([^)]+)\)',Path(file).read_text()):assert Path(p).is_file(),p
for k,h in json.loads(Path('../../papers/064-advantage/evidence.json').read_text()).items():
 assert hashlib.sha256((Path('../..')/k).read_bytes()).hexdigest()==h,k
assert Path('../../papers/index.html').read_text().count('064-advantage/main.pdf')==1
assert set(x.name+' passed' for x in Path('../../var/basketball_intelligence/bi19-v1').iterdir())=={x for x in Path('evidence/C-keyed.log').read_text().splitlines() if x.endswith(' passed')}
r=list(csv.DictReader(open('usage.csv')))
assert len(r)==len(set(x['run_id'] for x in r))
assert all(Path(x['evidence']).exists() for x in r)
print('Verified all links, evidence hashes, usage records and replay inventory.')
