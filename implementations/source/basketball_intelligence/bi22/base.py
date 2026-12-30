import os,datetime,hashlib,json,duckdb,numpy as np,pandas as pd
from pathlib import Path
if not __debug__ or os.environ.get('BI22_PRIVATE')!='owner-session' or str(datetime.date.today())!='2026-12-30':raise PermissionError('renew private scope')
for line in Path('pre.sha256').read_text().splitlines():
 h,p=line.split('  ');assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
assert not json.loads(Path('../bi17/current.json').read_text())['revocations_known']
os.umask(0o077)
root=Path('../../var/basketball_intelligence')
v=root/'bi20-v1'; parent=root/'bi21-v1';d=root/'bi22-v1';old=root/'study060-r1'
assert not d.is_symlink()
d.mkdir(exist_ok=True)
db=duckdb.connect(config={'threads':1,'memory_limit':'4GB'})
q=db.execute
metrics=['cut','dunk','layup','lob','rim']
def save(df,name):
 b=df.to_csv(index=False,float_format='%.10g').encode()
 f=d/(name+'.csv')
 if f.exists():assert f.read_bytes()==b,name
 else:f.write_bytes(b)
 print(name,len(df),hashlib.sha256(b).hexdigest(),flush=True)
assert d.name=='bi22-v1'
prior=root/'bi19-v1'
q(f"create view ids as from '{v}/ids.csv'; create view folds as from '{v}/splits.csv';create view live as from '{prior}/controls.parquet'")
