from pathlib import Path
import json,hashlib,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def build():
 d=Path(__file__).parent/'037-reconstruction'
 files=sorted((d/'tables').glob('*.csv'))
 (d/'evidence.json').write_text(json.dumps({str(p.relative_to(d.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
 (d/'materials/experimental_log.md').write_text('# V27 aggregate evidence\n\n'+'\n'.join('## '+p.stem+'\n\n    '+p.read_text().replace('\n','\n    ') for p in files))
 def rows(k):return list(csv.DictReader((d/'tables'/(k+'.csv')).open()))
 sc={r['model']:r for r in rows('scores') if r['group']=='All'}
 assert len(sc)==55 and all(int(r['eligible'])==68670 and int(r['spans'])==80 for r in sc.values())
 assert int(sc['v21']['hits'])==30070 and int(sc['v17']['hits'])==32673
 with (d/'scoretable.tex').open('w') as f:
  for k in 'v14 v15 v16 v17 v18 v19 v20 v21 BCRTS v22 TDCG v23 v24 v25 v26 fusion A B C D E v27'.split():
   r=sc[k];f.write(f"{k.upper()} & {r['started']} & {r['success']} & {r['hits']} & {r['issued']} & {float(r['recall_pct']):.2f} & {float(r['precision_pct']):.2f}"+r'\\'+'\n')
 with (d/'stressrows.tex').open('w') as f:
  for r in rows('falsify'):
   f.write(r['mode'].replace('_',' ')+' & '+r['held']+' & '+r['hits']+r'\\'+'\n')
 native=rows("native27")
 assert len(native)==4 and len({r["n"] for r in native})==1
 text="The separate 901-frame native sample uses direct detection every third frame and at cuts. The old check frames overlapped direct detection, so we established new shared skipped frames at offset five modulo twelve. Agreement F1 against the same detector on these frames is "+", ".join(r["tag"]+" "+format(float(r["f1"]),".3f") for r in native)+". The latest run took "+format(float(native[-1]["seconds"]),".1f")+" seconds with concurrent work. These are detector consistency scores on unrelated footage."
 (d/'native.tex').write_text(text)
 def save(fig,k):
  fig.tight_layout();fig.savefig(d/(k+'.pdf'));fig.savefig(d/('materials/figures/'+k+'.png'),dpi=170);plt.close(fig)
 import numpy as np
 def vec(q,k):return [float(x[k]) for x in q]
 assert int(sc['v23']['hits'])==32408 and sc['v23']['success']=='5'
 fig,ax=plt.subplots(1,2,figsize=(9,3.3))
 tags='v17 v24 v25 v26 fusion A B C D E v27'.split()
 for a,k,title in zip(ax,['hits','started'],['Additional positions within 5 ft','Additional correct entries']):
  diff=[int(sc[t][k])-int(sc['v17'][k]) for t in tags]
  a.barh(tags,diff,color='#187970');a.set_title(title);a.invert_yaxis()
  a.spines[['top','right']].set_visible(False)
 save(fig,'forest')
 fig,axs=plt.subplots(2,2,figsize=(9,5))
 q=rows('series27');x=np.array(vec(q,'step'))/5
 for a,keys,title in zip(axs.flat,[['error','translation','pair'],['phase'],['camera','ambiguity'],['ball']],['Named, centroid and edge errors (ft)','Learned time displacement (ms)','Translation (ft) and exchange weight','Planar ball error (ft)']):
  for k in keys:a.plot(x,vec(q,k),label=k)
  a.set_title(title);a.set_xlabel('Seconds from window start');a.spines[['top','right']].set_visible(False)
  if len(keys)>1:a.legend(fontsize=7)
 save(fig,'diagnostic')
if __name__=='__main__':build()
