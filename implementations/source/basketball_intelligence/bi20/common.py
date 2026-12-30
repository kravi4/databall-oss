from pathlib import Path
import os,duckdb,hashlib
os.umask(0o077)
base=Path('../../var/basketball_intelligence')
old=base/'study060-r1'
parentdir=base/'bi18-v1';prior=base/'bi19-v1';out=base/'bi20-v1'
def connect():
 if not __debug__ or os.environ.get('BI20_LOCAL')!='session-approved' or out.is_symlink():raise PermissionError
 for line in Path('pre.sha256').read_text().splitlines():
    h,p=line.split('  ')
    if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:raise ValueError(p)
 db=duckdb.connect(config={'threads':4,'memory_limit':'5GB','preserve_insertion_order':False})
 db.execute(f"""create view controls as from '{base}/bi01c-v3/ledger.parquet';
 create view events as from '{base}/bi01c-v3/revised.parquet';
 create view links as from '{base}/bi01a-v1/links.parquet';
 create view parent as select * from '{old}/results/local.parquet' where raw_ok or matched_ok""")
 return db
metrics=['cut','dunk','layup','lob','rim']
def split(game):
 return int(hashlib.sha256(('BI20|'+game).encode()).hexdigest(),16)%10
