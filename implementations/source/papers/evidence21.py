from pathlib import Path
import json,hashlib,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def build():
 d=Path(__file__).parent/'019-reconstruction'
 files=sorted((d/'tables').glob('*.csv'))
 (d/'evidence.json').write_text(json.dumps({str(p.relative_to(d.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
 (d/'materials/experimental_log.md').write_text('# V21 aggregate evidence\n\n'+'\n'.join('## '+p.stem+'\n\n    '+p.read_text().replace('\n','\n    ') for p in files))
 def rows(k):return list(csv.DictReader((d/'tables'/(k+'.csv')).open()))
 sc={r['model']:r for r in rows('scores') if r['group']=='All'}
 assert len(sc)==42 and all(int(r['eligible'])==68670 and int(r['spans'])==80 for r in sc.values())
 assert int(sc['v21']['hits'])==30070 and int(sc['v17']['hits'])==32673
 with (d/'scoretable.tex').open('w') as f:
  for k in 'v14 v15 v16 v17 v18 v19 v20 B C D E F BCF BCDF v21 strict'.split():
   r=sc[k];f.write(f"{k.upper()} & {r['started']} & {r['success']} & {r['hits']} & {r['issued']} & {float(r['recall_pct']):.2f} & {float(r['precision_pct']):.2f}"+r'\\'+'\n')
 def save(fig,k):
  fig.tight_layout();fig.savefig(d/(k+'.pdf'));fig.savefig(d/('materials/figures/'+k+'.png'),dpi=170);plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(8,2.65),gridspec_kw={'width_ratios':[2,1]})
 for a,keep in zip(ax,[False,True]):
  rs=[r for r in rows('effects') if (r['component']=='E')==keep]
  for i,r in enumerate(rs):
   a.plot([float(r['minimum']),float(r['maximum'])],[i]*2,color='#93aabb',linewidth=5)
   a.scatter(float(r['shapley']),i,color='#a33c24' if float(r['shapley'])<0 else '#087867',zorder=5)
  a.set_yticks(range(len(rs)),[r['component'] for r in rs]);a.set_xlabel('Change in correct positions')
  a.set_title('Identity' if keep else 'Other components');a.grid(axis='x',alpha=.18);a.ticklabel_format(axis='x',useOffset=False)
 save(fig,'forest')
 fig,a=plt.subplots(figsize=(7,2.9))
 for k,color in [('v17','#213b57'),('v21','#b33826'),('BCF','#008677')]:
  r=[r for r in rows('streaks') if r['model']==k and r['group']=='All' and r['pct']]
  a.plot([float(x['seconds']) for x in r],[float(x['pct']) for x in r],'o-',label=k,color=color,alpha=.88)
 a.set_xlabel('Window duration (seconds)');a.set_ylabel('Held windows (%)');a.legend();a.grid(alpha=.2)
 save(fig,'diagnostic')
if __name__=='__main__':build()
