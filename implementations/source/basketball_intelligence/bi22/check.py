from pathlib import Path
import hashlib,json,re,csv
lib=Path('../../papers/069-collective')
d=Path('../../var/basketball_intelligence/bi22-v1')
for f in [Path('README.md'),d/'notebook.md',*d.glob('case-*/report.md')]:
 for href in re.findall(r'\]\(([^)]+)\)',f.read_text()):assert (f.parent/href).is_file(),href
pins=json.loads((lib/'evidence.json').read_text())
for p,h in pins.items():
 with (Path('../..')/p).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,p
for p,h in json.loads((lib.parent/'manifest.json').read_text()).items():
 if p.startswith('069-collective/') or p=='evidence69.py':assert hashlib.sha256((lib.parent/p).read_bytes()).hexdigest()==h
assert (lib.parent/'index.html').read_text().count('069-collective/main.pdf')==1
assert len(list(d.glob('case-*/report.md')))==21
assert 'six refusals and Castle lookup passed' in Path('evidence/C-reports.log').read_text()
for f in ['study','program']:
 assert not re.search(r'Warning:|undefined|Overfull|Missing character',Path('evidence/'+f+'.log').read_text())
runs=list(csv.DictReader(open('usage.csv')))
assert len(set(t['run_id'] for t in runs))==len(runs)
assert all(Path(t['evidence']).exists() for t in runs)
print(len(pins),'pins, paper manifest, report links, model replay and usage IDs verified')
for a,b,needle in [('A-search','A-replay','retrieval '),('B-transfer','B-replay-transfer','predictions '),('B-transfer','B-replay-transfer','transfer '),('B-lineup','B-replay-lineup','lineup_games ')]:
 lines=lambda x:next(s for s in Path('evidence/'+x+'.log').read_text().splitlines() if s.startswith(needle))
 assert lines(a)==lines(b)
assert len(list(csv.DictReader(open(d/'swap_intervals.csv'))))==12
print('discovery, transfer and lineup replay matched')
