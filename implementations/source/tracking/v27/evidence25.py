from pathlib import Path
import json,hashlib,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def build():
 d=Path(__file__).parent/'035-reconstruction'
 files=sorted((d/'tables').glob('*.csv'))
 (d/'evidence.json').write_text(json.dumps({str(p.relative_to(d.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
 (d/'materials/experimental_log.md').write_text('# V25 aggregate evidence\n\n'+'\n'.join('## '+p.stem+'\n\n    '+p.read_text().replace('\n','\n    ') for p in files))
 def rows(k):return list(csv.DictReader((d/'tables'/(k+'.csv')).open()))
 sc={r['model']:r for r in rows('scores') if r['group']=='All'}
 assert len(sc)==49 and all(int(r['eligible'])==68670 and int(r['spans'])==80 for r in sc.values())
 assert int(sc['v21']['hits'])==30070 and int(sc['v17']['hits'])==32673
 with (d/'scoretable.tex').open('w') as f:
  for k in 'v14 v15 v16 v17 v18 v19 v20 v21 BCRTS v22 TDCG v23 v24 A B C D E v25'.split():
   r=sc[k];f.write(f"{k.upper()} & {r['started']} & {r['success']} & {r['hits']} & {r['issued']} & {float(r['recall_pct']):.2f} & {float(r['precision_pct']):.2f}"+r'\\'+'\n')
 def save(fig,k):
  fig.tight_layout();fig.savefig(d/(k+'.pdf'));fig.savefig(d/('materials/figures/'+k+'.png'),dpi=170);plt.close(fig)
 import numpy as np
 def vec(q,k):return [float(x[k]) for x in q]
 assert int(sc['v23']['hits'])==32408 and sc['v23']['success']=='5'
 fig,axs=plt.subplots(2,2,figsize=(9,5.6))
 a,b,c,e=axs.flat
 r=rows('native25')
 a.bar([x['tag'] for x in r],vec(r,'f1'),color='#31777b');a.set(ylim=(0,1),ylabel='Flow agreement F1')
 for k in ['heat25','fine25']:
  r=[v for v in rows(k) if v['split']=='test']
  b.plot([v['task'] for v in r],vec(r,'f1'),'o-',label=k)
 b.legend();b.set_ylabel('Center F1')
 r=rows('effects')
 c.barh([v['component'] for v in r],vec(r,'shapley'));c.set_xlabel('Average marginal hits')
 r=rows('screen25')
 e.barh([v['condition'] for v in r],vec(r,'event'));e.set(xlabel='Defender agreement',xlim=(0,1))
 save(fig,'forest')
 fig,axs=plt.subplots(2,2,figsize=(9,5.6))
 a,b,c,e=axs.flat
 for tag in ['v17','v23','v24','v25']:
  r=[x for x in rows('scores') if x['model']==tag and x['group']=='All'][0]
  a.scatter(float(r['recall_pct']),float(r['precision_pct']));a.annotate(tag,(float(r['recall_pct']),float(r['precision_pct'])),xytext=(4,0),textcoords='offset points')
 a.set(xlabel='Recall (%)',ylabel='Precision (%)',xlim=(47,48.2))
 for k in ['single','pooled','learned']:
  r=[x for x in rows('jersey25') if x['model']==k]
  b.plot([0,1,2],np.array(vec(r,'correct'))/vec(r,'n'),'o-',label=k)
 b.legend();b.set(xlabel='Held group',ylabel='Correct / eligible',xticks=[0,1,2])
 for k in ['0.98','1','1.02']:
  r=[x for x in rows('synthetic_time') if x['rate']==k]
  c.plot(vec(r,'drop'),vec(r,'p95'),'o-',label=k)
 c.legend();c.set(xlabel='Fraction dropped',ylabel='Synthetic p95 (s)')
 r=rows('reliability');e.plot(vec(r,'coverage'),1-np.array(vec(r,'precision')),'o-');e.set(xlabel='Matched coverage',ylabel='Miss fraction')
 save(fig,'diagnostic')
if __name__=='__main__':build()
