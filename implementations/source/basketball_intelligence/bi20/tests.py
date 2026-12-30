from analyst import *
from authorize import check
db=connect()
r=db.execute(f"from '{out}/search.parquet'").df()
scorecheck(r)
for text in ['unknown player dunks','open layups','Smith dunks','cuts 2015','Dunks 2027','dunks strict sensitivity','film','delete ranks','confirmed','gravity','why rim']:
 try:plan(r,text)
 except ValueError:pass
 else:raise AssertionError(text)
x=plan(r,'Castle with Wembanyama dunks 2026')[1]
assert x.id==plan(r,'Victor Wembanyama to Stephon Castle dunk attempts 2026')[1].id
assert round(x.deltaf,2)==2.03 and not x.shortlist
prepare(db,2026)
ev,g,interval=recount(db,x)
assert len(ev)==277 and len(g)==43 and ev[ev.dunk].direct.sum()==8
assert len(set(g[g.fold<6].index)&set(g[g.fold>=6].index))==0
try:
 bad=x.copy();bad['deltaf']+=.1
 recount(db,bad)
except AssertionError:pass
else:raise AssertionError('unverified claim')
os.environ.pop('BI20_LOCAL')
try:check()
except PermissionError:pass
else:raise AssertionError('missing authorization')
print('Refusals, directions, benchmark, overlap, tamper and scope checks passed')
