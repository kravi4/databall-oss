from pathlib import Path
import json,hashlib,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def build():
 d=Path(__file__).parent/'029-reconstruction'
 files=sorted((d/'tables').glob('*.csv'))
 (d/'evidence.json').write_text(json.dumps({str(p.relative_to(d.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
 (d/'materials/experimental_log.md').write_text('# V23 aggregate evidence\n\n'+'\n'.join('## '+p.stem+'\n\n    '+p.read_text().replace('\n','\n    ') for p in files))
 def rows(k):return list(csv.DictReader((d/'tables'/(k+'.csv')).open()))
 sc={r['model']:r for r in rows('scores') if r['group']=='All'}
 assert len(sc)==52 and all(int(r['eligible'])==68670 and int(r['spans'])==80 for r in sc.values())
 assert int(sc['v21']['hits'])==30070 and int(sc['v17']['hits'])==32673
 with (d/'scoretable.tex').open('w') as f:
  for k in 'v14 v15 v16 v17 v18 v19 v20 v21 BCRTS v22 T I D C G TDCG v23'.split():
   r=sc[k];f.write(f"{k.upper()} & {r['started']} & {r['success']} & {r['hits']} & {r['issued']} & {float(r['recall_pct']):.2f} & {float(r['precision_pct']):.2f}"+r'\\'+'\n')
 def save(fig,k):
  fig.tight_layout();fig.savefig(d/(k+'.pdf'));fig.savefig(d/('materials/figures/'+k+'.png'),dpi=170);plt.close(fig)
 import numpy as np
 def vec(q,k):return [float(x[k]) for x in q]
 assert int(sc['v23']['hits'])==32408 and sc['v23']['success']=='5'
 fig,axs=plt.subplots(2,2,figsize=(9,5.6))
 a,b,c,e=axs.flat
 r=rows('prefix')[:-1]
 a.plot(vec(r,'history'),vec(r,'held'),'o-');a.set(xlabel='History limit (seconds)',ylabel='Held spans out of 80')
 b.plot(vec(r,'history'),vec(r,'jumps'),'o-');b.set(xlabel='History limit (seconds)',ylabel='Within-shot token breaks')
 r=rows('effects')
 c.barh([z['component'] for z in r],vec(r,'shapley'),color=['#357e80','#b85934','#b85934','#357e80','#357e80']);c.set_xlabel('Marginal hits vs V17')
 for tag in ['v17','v23']:
  r=[v for v in rows('hazard') if v['model']==tag and int(v['risk']) and int(v['index'])<21]
  e.step(vec(r,'index'),np.cumprod(1-np.array(vec(r,'failed'))/vec(r,'risk')),label=tag)
 e.legend();e.set(xlabel='Required sample',ylabel='Cumulative survival')
 save(fig,'forest')
 fig,axs=plt.subplots(2,2,figsize=(9,5.6))
 a,b,c,e=axs.flat
 for tag in ['linear','v22','v23']:
  r=[v for v in rows('stress23') if v['model']==tag and int(v['duration'])==0]
  a.plot([v['kind'] for v in r],vec(r,'mae'),'o-',label=tag)
 a.legend();a.set_ylabel('Mean error (ft)')
 for z in rows('transfer'):
  b.scatter(float(z['mae']),int(z['hits']));b.annotate(z['model'],(float(z['mae']),int(z['hits'])),xytext=(3,2),textcoords='offset points')
 b.set(xlabel='Natural gap mean error (ft)',ylabel='Hits out of 528',xlim=(20.5,26.5),ylim=(65,114))
 r=rows('perturb')
 for k in ['nearest','joint']:c.plot(vec(r,'sigma'),np.array(vec(r,k))/1520,'o-',label=k)
 c.legend();c.set(xlabel='Noise per axis (ft)',ylabel='ACB defender agreement')
 r=rows('reliability');e.plot(vec(r,'coverage'),1-np.array(vec(r,'precision')),'o-');e.set(xlabel='Matched coverage',ylabel='Miss fraction')
 save(fig,'diagnostic')
if __name__=='__main__':build()
