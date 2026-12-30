"""Saved local BI18 diagnostics. Invoke in bi18."""
from pathlib import Path
import csv, json,hashlib,os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
if os.environ.get('BI18_LOCAL')!='session-approved':raise PermissionError
lib=Path('../../papers/063-shotmix')
d=Path('../../var/basketball_intelligence/bi18-v1')
pins={}
for p in [*d.iterdir(),*Path('.').glob('*.py'),Path('pre.sha256'),Path('protocol.md'),Path('decision.md'),Path('evidence/C-replay.log'),Path('../../papers/evidence63.py')]:
 if p.is_file():pins[str(p.resolve().relative_to(Path('../..').resolve()))]=hashlib.sha256(p.read_bytes()).hexdigest()
(lib/'evidence.json').write_text(json.dumps(pins,indent=2,sort_keys=True))
def read(n):return list(csv.DictReader((d/(n+'.csv')).open()))
def strict(n):return [x for x in read(n) if x['comp']=='regular_season' and x['tier']=='strict']
flow=strict('coverage')
scores=strict('score_neutral')
models=['value','zone','space','time','neutral','person']
a=np.array([[float(x['n'])]+[float(x['b_'+k]) for k in models] for x in strict('ablation') if int(x['season'])>2015])
b=a[:,1:].sum(0)/a[:,0].sum()
delta=a[:,5]-a[:,3]
diff=delta.sum()/a[:,0].sum()
se=np.linalg.norm(delta-diff*a[:,0])/a[:,0].sum()
print('Brier',b,'delta vs spatial',diff,'game SE',se,'N',a[:,0].sum())
assert sum(int(t['n']) for t in read('score_neutral'))==2434129
rows=[]
for y in range(2015,2027):
 t={x['mode']:x for x in flow if int(x['season'])==y}
 k=next(x for x in scores if int(x['season'])==y)
 rows.append(' & '.join([str(y),k['n'],k['missing'],*[t[m]['supported'] for m in ['raw','game','role','tight','exact']],t['role']['shot_ok'],f"{float(k['brier']):.4f}"])+r'\\')
(lib/'annual.tex').write_text('\n'.join(rows))
names=['Fox','Castle','Harper']
e=[x for x in read('examples') if x['i']=='1641705']
colors=['#067469','#cd5527','#224aa1']
f,axes=plt.subplots(1,3,figsize=(9,2.35),layout='constrained')
for ax,metric,title in zip(axes,['quality','execution','team'],['Expected FG points / shot','Residual points / shot','Team points / 100']):
 ax.axvline(0,color='#8595a6',ls=':',lw=1)
 for i,r in enumerate(sorted([x for x in e if x['metric']==metric],key=lambda x:x['j'])):
  v,l,h=[float(r[k]) for k in ('delta','low','high')]
  ax.plot([l,h],[2-i]*2,color=colors[i]);ax.scatter(v,2-i,color=colors[i])
 ax.set(yticks=[2,1,0],yticklabels=names if ax==axes[0] else [],ylim=(-.5,2.5))
 ax.set_title(title,fontsize=10)
 ax.spines[['top','left','right']].set_visible(False)
 ax.tick_params(length=0)
def save(f,n):
 f.savefig(lib/(n+'.pdf'));f.savefig(lib/'materials'/(n+'.png'),dpi=160);plt.close(f)
save(f,'forest')
f,ax=plt.subplots(figsize=(7,2.2),layout='constrained')
ax.barh(range(6),b-.22,left=.22,color=['#63778c']*4+['#067469','#cd5527'])
ax.set(yticks=range(6),yticklabels=['Shot value','Zone','Spatial','Spatial + clock','Neutral + family','Personalized'],xlim=(.22,.245),xlabel='Brier score, lower is better (truncated axis)')
ax.spines[['top','right']].set_visible(False)
save(f,'diagnostic')
(lib/'materials/experimental_log.md').write_text('# Private BI18\n\nBrier scores by value, zone, spatial, clock, family and shooter\n\n'+str(b)+'\n\nPaired neutral minus spatial and game SE '+str((diff,se))+'\n\nAudit BI18 coverage.csv, examples.csv, robustness.csv and decision.md. Session-limited. No external services.\n')
