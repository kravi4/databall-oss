from pathlib import Path
import csv,json,hashlib,os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if os.environ.get('BI19_LOCAL')!='session-approved':raise PermissionError
lib=Path('../../papers/064-advantage')
d=Path('../../var/basketball_intelligence/bi19-v1')
def read(name):return list(csv.DictReader(open(d/(name+'.csv'))))
def save(f,n):
 f.savefig(lib/(n+'.pdf'));f.savefig(lib/'materials'/(n+'.png'),dpi=175);plt.close(f)
c={list(t.values())[0]:t for t in read('castle')}
keys=['fga','rim','dunk','expected']
labels=['All attempts','Close twos','Dunks','Expected FG points']
fig,ax=plt.subplots(figsize=(7.4,2.4),layout='constrained')
ax.axvline(0,ls=':',color='#708090')
for i,k in enumerate(keys):
 t=c[k];v=float(t['delta']);y=3-i
 col='#067469' if v>0 else '#bd5427'
 ax.plot([float(t['low']),float(t['high'])],[y,y],color=col);ax.scatter(v,y,color=col)
 ax.text(5,y,f'{v:+.2f}',va='center',color=col)
ax.set(yticks=range(4),yticklabels=labels[::-1],ylim=(-.5,3.5),xlim=(-11,7.5),xlabel='Castle with Wembanyama minus without, per 100 possessions')
ax.spines[['left','top','right']].set_visible(False);ax.tick_params(length=0)
save(fig,'forest')
rows=[];gains=[]
s=read('shoot_summary');r=read('network_summary')
for year in range(2015,2027):
 k=str(year)+'/regular_season/strict'
 b={t['model']:t for t in s if t['group']==k}
 n={t['model']:t for t in r if t['group']==k}
 row=[str(year),b['hier']['n']]+[f"{float(b[m]['loss']):.5f}" for m in ['pneutral','pperson','hier']]
 row+=[f"{float(n[m]['logloss_or_RMSE']):.5f}" if n else '---' for m in ['rapm','pooled']]
 rows.append(' & '.join(row)+r'\\')
 if year>2015:gains.append(-float(b['hier']['delta'])*1000)
(lib/'annual.tex').write_text('\n'.join(rows))
fig,ax=plt.subplots(figsize=(7.4,2.3),layout='constrained')
ax.bar(range(2016,2027),gains,color=['#067469' if v>0 else '#bd5427' for v in gains])
ax.axhline(1,ls='--',color='#334458',label='Preregistered margin')
ax.axhline(0,lw=.7,color='black')
ax.set(xticks=range(2016,2027),ylabel='Brier gain × 1,000',xlabel='Season ending')
ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,loc='lower right',fontsize=8)
save(fig,'diagnostic')
print(rows,flush=True)
(lib/'materials/experimental_log.md').write_text('# BI19 private session\n\nStrict regular-season shot Brier and team RMSE. Frozen models and games under bi19-v1. See the evidence index and protocol before reuse.\n\n'+'\n\n'.join(rows))
pins={}
for p in [*d.iterdir(),*Path('.').glob('*.py'),Path('protocol.md'),Path('decision.md'),Path('pre.sha256'),Path('../../papers/evidence64.py'),Path('../bi18/SHA256SUMS')]:
 if p.is_file():pins[str(p.resolve().relative_to(Path('../..').resolve()))]=hashlib.sha256(p.read_bytes()).hexdigest()
(lib/'evidence.json').write_text(json.dumps(pins,indent=2,sort_keys=True))
