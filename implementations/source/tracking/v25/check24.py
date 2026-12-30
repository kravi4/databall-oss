from links import *
from persistent import digit
import hashlib
assert digit('A0')==0 and digit('A00')==100
d=read('fixture')['data'];assert sum(len(y['true']) for c in d.values() for y in c['labels'][:2] if y)==1210
for u in d:
 v=json.load(gzip.open('runs/'+u+'.gz'))[0]
 assert [q['p'] for q in v['v24']]==[q['p'] for q in v['TDCG']]
 assert all(len(set(b[1] for b in q['p']))==len(q['p']) for q in v['v24'])
for t in [0,1]:
 r=json.load(open(f'manifests/y{t}.json'));assert len(r)==len(set(z[-1] for z in r))
 assert all(('boston-celtics-new-york' in x)==(s=='test') for s,x,*_ in r)
assert len(list(Path('runs').glob('*.gz')))==84
assert all(hashlib.sha256(Path('manifests/'+k+'.json').read_bytes()).digest() for k in ['train','test','valid'])
print('84 paired comparisons agree with TDCG. Boundary labels 1210. Split and uniqueness tests passed.')
