from pathlib import Path
import hashlib,json,re,csv
for k in re.findall(r'\]\(([^)]+)\)',Path('README.md').read_text()):assert Path(k).is_file(),k
for k,h in json.loads(Path('../../papers/063-shotmix/evidence.json').read_text()).items():
 assert hashlib.sha256((Path('../..')/k).read_bytes()).hexdigest()==h,k
assert Path('../../papers/index.html').read_text().count('063-shotmix/main.pdf')==1
r=list(csv.DictReader(open('usage.csv')))
assert len(r)==len(set(x['run_id'] for x in r))
assert all(Path(x['evidence']).exists() for x in r)
print('Evidence, run keys and local links verified')
