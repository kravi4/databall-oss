from base import *
pins={}
for num in ['065-discovery','068-scout']:
 data=json.loads(Path('../../papers',num,'evidence.json').read_text())
 for k,h in data.items():
  if k.startswith('var/basketball_intelligence/'):
   with (Path('../..')/k).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,k
   pins[k]=h
for p in [prior/'actions.parquet',prior/'controls.parquet',old/'names.csv',root/'bi01c-v3/revised.parquet',root/'bi01c-v3/ledger.parquet',Path('../../var/databall.duckdb'),*old.glob('keys*.parquet')]:
 with p.open('rb') as f:pins[str(p.relative_to('../..'))]=hashlib.file_digest(f,'sha256').hexdigest()
(d/'inputs.json').write_text(json.dumps(pins,indent=2,sort_keys=True))
print(len(pins),'inputs and inherited data hashes')
