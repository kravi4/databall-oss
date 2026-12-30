"""Local aggregates only. Run from basketball_intelligence/bi17."""
import csv,json,hashlib,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parent
d=base/'061-teammates'
s=base.parent/'basketball_intelligence/bi17'
sys.path.insert(0,str(s))
import eligibility
eligibility.verify()
for p,h in json.load(open('output.json')).items():
 if eligibility.sha(p)!=h:raise ValueError(p)
results=base.parent/'var/basketball_intelligence/study060-r1/results'
allrows=list(csv.DictReader(open(results/'coverage.csv')))
flow=[x for x in allrows if x['comp']=='regular_season' and x['tier']=='strict']
ex=list(csv.DictReader(open(results/'examples.csv')))
m=[x for x in ex if x['mode']=='matched' and x['i']!='1641705' and x['metric']=='B01']
assert len(m)==12 and len(ex)==60 and all(int(x['failed'])==0 for x in ex)
def table(file,rows):
 (d/file).write_text(''.join(' & '.join(r)+r'\\'+'\n' for r in rows))
table('annual.tex',[[x['season']]+[f'{int(x[k]):,}' for k in ['total','retained','placed','raw_n','matched_n']] for x in flow])
sp=[x for x in ex if x['i']=='1641705']
def interval(x):return f"{float(x['delta']):+.1f} [{float(x['low']):+.1f}, {float(x['high']):+.1f}]"
def get(x,mode,metric):
 return next(r for r in ex if all(x[k]==r[k] for k in ['year','i','j']) and r['mode']==mode and r['metric']==metric)
table('spurs.tex',[[x['recipient'],x['metric'],get(x,'raw',x['metric'])['delta'] and f"{float(get(x,'raw',x['metric'])['delta']):+.1f}",interval(x),x['mass']] for x in sp if x['mode']=='matched'])
for file,rows in [('forest',m),('diagnostic',[x for x in sp if x['mode']=='matched' and x['metric']=='B01'])]:
 fig,axes=plt.subplots(1,2,figsize=(10,5 if file=='forest' else 2.6),sharey=True,layout='constrained')
 for ax,metric,col in zip(axes,['B01','B02'],['#126456','#24599c']):
  for i,x in enumerate(rows):
   r=get(x,'matched',metric)
   a,b,c=map(float,[r['low'],r['delta'],r['high']])
   ax.plot([a,c],[-i,-i],c=col,lw=2)
   ax.scatter([b],[-i],s=30,c=col,zorder=5)
   ax.scatter([float(get(x,'raw',metric)['delta'])],[-i+.16],marker='x',s=24,c='#a25220',zorder=5)
  ax.set_yticks([-i for i in range(len(rows))],[x['year']+'   '+x['source']+' → '+x['recipient'] if file=='forest' else x['recipient'] for x in rows],fontsize=10)
  ax.set_title('Live points' if metric=='B01' else 'Field-goal attempts',loc='left',fontweight='bold',color=col)
  ax.axvline(0,c='#888888',lw=1,ls='--');ax.grid(axis='x',alpha=.15)
  for spine in ax.spines.values():spine.set_visible(False)
  ax.set_xlabel('On minus off per 100')
 fig.savefig(d/(file+'.pdf'));fig.savefig(d/'materials'/(file+'.png'),dpi=150);plt.close(fig)
(d/'materials/experimental_log.md').write_text('# Study 061 · Private descriptive study\n\nSession protocol 060. Labels are retrospective. Do not publish or infer causality. See BI17 protocol for suppression, resampling and selection.\n\n'+(d/'annual.tex').read_text()+'\n'+(d/'spurs.tex').read_text())
(d/'evidence.json').write_text(json.dumps({str((s/k).relative_to(base.parent)):eligibility.sha(s/k) for k in ['decision.md','protocol.md','plan.sha256','output.json','intermediates.json','analyze.py','sample.sql','contrast.sql','study.py','evidence/pairs-direct2.log','evidence/pairs-release.log']},indent=1))
