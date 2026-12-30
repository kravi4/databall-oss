from sensors import *
import base64,itertools
from pathlib import Path
d=read('fixture');base=json.load(gzip.open('baseline/predictions.json.gz'))['v17']
out={};arms=[''.join(a) for n in range(1,5) for a in itertools.combinations('ABCDE',n)]+['fusion','v17','v18','v26','v24','v25','v27']
for u,l in sorted(d['data'].items()):
 v=json.load(gzip.open('runs/'+u+'.gz'))[0];v['v17']=base[u]
 z={k:[[[n,round(x,2),round(y,2)] for n,id,x,y in s['p']] for s in v[k]] for k in arms}
 z['ref']=[[[n,*p] for n,p in s['true'].items()] if s else [] for s in l['labels']]
 z['time']=[round(a['phase']*1000) for a in v['v27']]
 z['swap']=[round(max(a['swapProb'].values(),default=0),5) for a in v['v27']]
 z['provider']='SportVU' if u.startswith('00215') else 'Game Pulse'
 out[u]=base64.b64encode(gzip.compress(json.dumps(z,separators=(',',':')).encode(),compresslevel=1,mtime=0)).decode()
Path('comparison.html').write_text(Path('compare.html').read_text().replace('PAYLOAD',json.dumps(out)))
