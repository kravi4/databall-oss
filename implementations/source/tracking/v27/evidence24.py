from pathlib import Path
import json,hashlib,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def build():
 d=Path(__file__).parent/'034-reconstruction'
 files=sorted((d/'tables').glob('*.csv'))
 (d/'evidence.json').write_text(json.dumps({str(p.relative_to(d.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
 (d/'materials/experimental_log.md').write_text('# V24 aggregate evidence\n\n'+'\n'.join('## '+p.stem+'\n\n    '+p.read_text().replace('\n','\n    ') for p in files))
 def rows(k):return list(csv.DictReader((d/'tables'/(k+'.csv')).open()))
 sc={r['model']:r for r in rows('scores') if r['group']=='All'}
 assert len(sc)==53 and all(int(r['eligible'])==68670 and int(r['spans'])==80 for r in sc.values())
 assert int(sc['v21']['hits'])==30070 and int(sc['v17']['hits'])==32673
 with (d/'scoretable.tex').open('w') as f:
  for k in 'v14 v15 v16 v17 v18 v19 v20 v21 BCRTS v22 T I D C G TDCG v23 v24'.split():
   r=sc[k];f.write(f"{k.upper()} & {r['started']} & {r['success']} & {r['hits']} & {r['issued']} & {float(r['recall_pct']):.2f} & {float(r['precision_pct']):.2f}"+r'\\'+'\n')
 def save(fig,k):
  fig.tight_layout();fig.savefig(d/(k+'.pdf'));fig.savefig(d/('materials/figures/'+k+'.png'),dpi=170);plt.close(fig)
 import numpy as np
 def vec(q,k):return [float(x[k]) for x in q]
 assert int(sc['v23']['hits'])==32408 and sc['v23']['success']=='5'
 fig,axs=plt.subplots(2,2,figsize=(9,5.6))
 a,b,c,e=axs.flat
 r=rows('detection')
 a.barh([v['model'] for v in r],vec(r,'f1'),color='#31777b');a.set(xlim=(0,1),xlabel='Box F1')
 r=rows('selective')
 b.plot(vec(r,'issued'),vec(r,'precision'),'o-');b.set(xlabel='Landmarks issued',ylabel='Correct fraction',ylim=(0,1))
 r=rows('effects')
 c.barh([v['component'] for v in r],vec(r,'shapley'));c.set_xlabel('Average marginal hits')
 r=rows('screen24')
 e.plot(vec(r,'sigma'),vec(r,'event_rate'),'o-');e.set(xlabel='Per-axis noise (ft)',ylabel='ACB defender agreement',ylim=(0,1))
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
