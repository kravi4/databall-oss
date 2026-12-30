from pathlib import Path
import eligibility as e,sys,json,csv
base=Path('../../var/basketball_intelligence/study060-r1')
def inspect():
 files={'names.csv'}|{f'{k}{y}.{ext}' for y in range(2015,2027) for k,ext in [('keys','parquet'),('flow','csv'),('pairs','parquet')]}
 if base.is_symlink() or {p.name for p in base.iterdir() if not p.is_dir()}!=files:raise ValueError('inventory')
 if any(p.is_symlink() for p in base.iterdir()):raise ValueError('links')
 if {int(x['season']) for x in csv.DictReader((base/'names.csv').open())}!=set(range(2015,2027)):raise ValueError('years')
 return {p:e.sha(base/p) for p in sorted(files)}
def verify():
 if inspect()!=json.load(open('intermediates.json')):raise ValueError('input drift')
if __name__=='__main__':
 if sys.argv[1:] == ['--freeze']:
  with open('intermediates.json','x') as f:json.dump(inspect(),f,indent=1)
 verify()
