import csv,json,re,hashlib
from pathlib import Path
root=Path('../../var/basketball_intelligence/bi20-v1')
for f in [Path('README.md'),Path('reports.md'),*list(root.glob('verified/*/report.md'))]:
 for p in re.findall(r'\]\(([^)]+)\)',f.read_text()):assert (f.parent/p).is_file(),p
pins=json.loads(Path('../../papers/065-discovery/evidence.json').read_text())
for k,h in pins.items():
 with (Path('../..')/k).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,k
assert Path('../../papers/index.html').read_text().count('065-discovery/main.pdf')==1
assert Path('evidence/B-search.log').read_text().splitlines()[0]==Path('evidence/B-repeat.log').read_text().splitlines()[0]
assert len(list(root.glob('verified/*/report.md')))==10
r=list(csv.DictReader(open('usage.csv')))
assert len(r)==len(set(x['run_id'] for x in r))
assert all(Path(x['evidence']).exists() for x in r)
print('Links, ten report bundles, repeat lock, run IDs and',len(pins),'evidence pins passed')
