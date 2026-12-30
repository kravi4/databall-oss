from pathlib import Path
import hashlib,json,re,csv
lib=Path('../../papers/068-scout')
d=Path('../../var/basketball_intelligence/bi21-v1')
for f in [Path('README.md'),d/'notebook.md',*d.glob('case-*/report.md')]:
 for href in re.findall(r'\]\(([^)]+)\)',f.read_text()):assert (f.parent/href).is_file(),href
pins=json.loads((lib/'evidence.json').read_text())
for p,h in pins.items():
 with (Path('../..')/p).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,p
for p,h in json.loads((lib.parent/'manifest.json').read_text()).items():
 if p.startswith('068-scout/') or p=='evidence68.py':assert hashlib.sha256((lib.parent/p).read_bytes()).hexdigest()==h
assert (lib.parent/'index.html').read_text().count('068-scout/main.pdf')==1
assert len(list(d.glob('case-*/report.md')))==21
assert 'refusal and retrieval checks passed' in Path('evidence/C-recount.log').read_text()
assert Path('evidence/A-repeat.log').read_text().count(': OK')==4
for f in ['study','program']:
 assert not re.search(r'Warning:|undefined|Overfull|Missing character',Path('evidence/'+f+'.log').read_text())
runs=list(csv.DictReader(open('usage.csv')))
assert len(set(t['run_id'] for t in runs))==len(runs)
assert all(Path(t['evidence']).exists() for t in runs)
print(len(pins),'pins, paper manifest, report links, model replay and usage IDs verified')
