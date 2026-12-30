from pathlib import Path
import hashlib,json,csv,os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
if os.environ.get('BI20_LOCAL')!='session-approved':raise PermissionError
d=Path('../../var/basketball_intelligence/bi20-v1')
lib=Path('../../papers/065-discovery')
def read(n):return list(csv.DictReader((d/n).open()))
def save(fig,n):
 fig.savefig(lib/(n+'.pdf'));fig.savefig(lib/'materials'/(n+'.png'),dpi=160);plt.close(fig)
a=read('shortlist.csv')
assert len(a)==50 and sum(x['metric']=='rim' for x in a)==49
f,ax=plt.subplots(figsize=(7,2.9),layout='constrained')
for row in a:
 x=float(row['delta']);y=float(row['deltah'])
 ax.scatter(x,y,color='#097670' if x*y>0 else '#c65d26',s=22)
ax.axhline(0,c='gray',lw=.6);ax.axvline(0,c='gray',lw=.6)
ax.plot([-11,11],[-11,11],ls=':',lw=.7,color='gray')
ax.set(xlabel='Discovery difference per 100',ylabel='Held-out difference',ylim=(-10,10))
ax.spines[['top','right']].set_visible(False)
save(f,'diagnostic')
a=[]
for p in (d/'verified').glob('*.json'):
 r=json.loads(p.read_text())
 if r['status']!='verified':continue
 path=Path(r['report'])
 t=path.read_text().splitlines()[0].split(' · ')[0][2:]
 g=read(path.parent.relative_to(d)/'games.csv')
 def rate(test):
  games=[x for x in g if (int(x['fold'])>=6)==test]
  return 100*sum(float(x['a1'])-float(x['a0']) for x in games)/sum(float(x['m']) for x in games)
 a.append((r['rank'],t.split(' → ')[0].removesuffix(' Jr.').split()[-1]+' → '+t.split()[-1],rate(False),rate(True)))
assert len(a)==10
f,ax=plt.subplots(figsize=(7.5,3.4),layout='constrained')
a.sort()
for i,(rank,name,x,y) in enumerate(a):
 j=len(a)-1-i
 ax.plot([x,y],[j,j],color='#adb9c1')
 ax.scatter(x,j,color='#17675e',label='Discovery' if not i else None)
 ax.scatter(y,j,color='#cc5427',marker='D',label='Held out' if not i else None)
ax.set(yticks=range(len(a)),yticklabels=[x[1] for x in a[::-1]],xlabel='Mechanism-specific change per 100')
ax.axvline(0,color='gray',lw=.7);ax.spines[['top','right','left']].set_visible(False)
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=2,frameon=False)
save(f,'forest')
years=defaultdict(lambda:[0]*5)
for x in read('counts.csv'):
 for i,k in enumerate(['family','ranked','tested','same_margin','discoveries']):years[x['season']][i]+=int(x[k])
(lib/'annual.tex').write_text('\n'.join(' & '.join([y]+list(map(str,v)))+r'\\' for y,v in sorted(years.items())))
(lib/'materials/experimental_log.md').write_text('# Private BI20\n\nSigned rate differences per 100, selected reports. See the locked search and held-game comparisons. No external distribution.\n\n'+str(a))
pins={}
for p in [*d.iterdir(),*(d/'verified').rglob('*'),*Path('.').glob('*.py'),Path('protocol.md'),Path('decision.md'),Path('pre.sha256'),Path('analyst_inputs.json'),Path('../../papers/evidence65.py'),Path('../bi19/SHA256SUMS')]:
 if p.is_file():pins[str(p.resolve().relative_to(Path('../..').resolve()))]=hashlib.sha256(p.read_bytes()).hexdigest()
(lib/'evidence.json').write_text(json.dumps(pins,indent=2,sort_keys=True))
