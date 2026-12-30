from pathlib import Path
import hashlib,json,zipfile,csv
d=Path('clearance')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def validate(rows):
    assert len(rows)==84 and len(set(q['clip'] for q in rows))==84
    assert all(q['access']=='0' and q['role']=='development' and q['first_hold'] for q in rows)
    assert len(set(q['game'] for q in rows))==7
    for sample,expected in [(rows,(84,12,80)),([r for r in rows if r['pilot']=='1'],(2,2,11))]:
        assert (len(sample),sum(int(r['historical_windows']) for r in sample),sum(int(r['historical_spans']) for r in sample))==expected
        assert len(set(r['provider'] for r in sample))==2
    assert len({q['game'] for q in rows if int(q['historical_windows'])})==5
rows=list(csv.DictReader((d/'scope.csv').open()))
validate(rows)
for x in [rows[:-1],rows[:83]+[rows[0]],[dict(rows[0],access='1')]+rows[1:],[dict(rows[0],role='evaluation')]+rows[1:]]:
    try:validate(x)
    except AssertionError:continue
    raise AssertionError('fault accepted')
for k,h in json.load(open(d/'sources.json')).items():assert sha(Path(k))==h
for k in ['footage','SportVU','GamePulse']:
    o=json.load(open(d/(k+'.json')))
    assert o['status']=='UNSIGNED' and not any(o['required'].values()) and o['scope_digest']==sha(d/'scope.csv')
assert json.load(open(d/'decision.json'))['disposition'] is None
def pack(p,files):
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):z.writestr(zipfile.ZipInfo(f.name),f.read_bytes())
    with zipfile.ZipFile(p) as z:assert z.testzip() is None
review=[d/k for k in ['appointment.json','reviewer.md','decision.json']]
pack(d/'reviewer-only.zip',review)
pack(Path('clearance.zip'),d.iterdir())
print(sha(Path('clearance.zip')),sha(d/'reviewer-only.zip'),'4 denials, 84 held')
