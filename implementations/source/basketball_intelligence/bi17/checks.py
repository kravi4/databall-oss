from pathlib import Path
import json, csv, hashlib,re
def check(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
n=0
for d in ['../../docs/basketball-intelligence/analyst-platform','../boston','../verification',*[f'../bi{x}' for x in range(10,17)]]:
    lines=(Path(d)/'SHA256SUMS').read_text().splitlines()
    for line in lines:
        h,p=line.split(None,1)
        check(Path(d)/p,h)
    print(d,len(lines))
    n+=len(lines)
assert n==857
for k,h in json.loads(Path('output.json').read_text()).items():
    check(Path(k),h)
for link in re.findall(r'\]\(([^)]+)\)',Path('README.md').read_text()):
    assert Path(link).exists(),link
out=Path('../../var/basketball_intelligence/study060-r1')
for f,size in [('results/coverage.csv',48),('results/examples.csv',60),('private_pairs.csv',50786)]:
    with (out/f).open() as file:assert sum(1 for _ in csv.DictReader(file))==size
print('Verified',n,'inherited hashes, output hashes, row counts and local links')
