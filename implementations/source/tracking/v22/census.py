import zipfile,gzip
from audit19 import *
main()
rows=list(csv.DictReader(open('results/inventory.csv')))
lookup={r['game']:r for r in rows if r['quality']!='empty'}
assert len(lookup)==1298
with zipfile.ZipFile(next((Path.home()/'databall/var/gamepulse').glob('*.zip'))) as z:
 out=[]
 for a in z.namelist():
  if not a.endswith('/tracking.jsonl.gz'):continue
  g=a.split('/')[-2]
  with gzip.open(z.open(a)) as f:n=sum(1 for x in f if x.strip())
  assert n==int(lookup[g]['frames'])
  out.append(dict(game=g,records=n,crc=z.getinfo(a).CRC))
 dump('pulse_records',out)
 assert len(out)==666 and sum(x['records'] for x in out)==19440900
