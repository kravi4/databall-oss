from pathlib import Path
import json,hashlib,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def build():
 d=Path(__file__).parent/'020-reconstruction'
 files=sorted((d/'tables').glob('*.csv'))
 (d/'evidence.json').write_text(json.dumps({str(p.relative_to(d.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
 (d/'materials/experimental_log.md').write_text('# V22 aggregate evidence\n\n'+'\n'.join('## '+p.stem+'\n\n    '+p.read_text().replace('\n','\n    ') for p in files))
 def rows(k):return list(csv.DictReader((d/'tables'/(k+'.csv')).open()))
 sc={r['model']:r for r in rows('scores') if r['group']=='All'}
 assert len(sc)==45 and all(int(r['eligible'])==68670 and int(r['spans'])==80 for r in sc.values())
 assert int(sc['v21']['hits'])==30070 and int(sc['v17']['hits'])==32673
 with (d/'scoretable.tex').open('w') as f:
  for k in 'v14 v15 v16 v17 v18 v19 v20 v21 C D E F G CEG BCRTS strict v22'.split():
   r=sc[k];f.write(f"{k.upper()} & {r['started']} & {r['success']} & {r['hits']} & {r['issued']} & {float(r['recall_pct']):.2f} & {float(r['precision_pct']):.2f}"+r'\\'+'\n')
 def save(fig,k):
  fig.tight_layout();fig.savefig(d/(k+'.pdf'));fig.savefig(d/('materials/figures/'+k+'.png'),dpi=170);plt.close(fig)
 import numpy as np
 def vec(r,k):return [float(z[k]) for z in r]
 fig,axs=plt.subplots(3,2,figsize=(9,8))
 a,b,c,e,f,g=axs.flat
 r=[z for z in rows('motion') if z['source']=='all' and z['model']=='graph' and int(z['missing'])]
 for key in ['linear','cubic','mae']:a.plot(vec(r,'missing'),vec(r,key),'o-',label='graph' if key=='mae' else key)
 a.set(xlabel='Hidden steps',ylabel='Error (ft)');a.legend()
 r=rows('pinhole');b.plot(vec(r,'step'),vec(r,'median_pixel'));b.set(xlabel='Camera optimization step',ylabel='Proxy error (px)')
 r=rows('time_hist');c.bar(['0','.2','.5','1','2+'],vec(r,'n'));c.set(xlabel='Absolute time error bin start (s)',ylabel='Unique events')
 r=rows('heat');v=np.array(vec(r,'count')).reshape(2,4)
 e.imshow(v,cmap='Blues',aspect='auto');e.set_xticks(range(4),['Position','Missing','Edge','Held']);e.set_yticks([0,1],['SportVU','Pulse'])
 for (i,j),x in np.ndenumerate(v):e.text(j,i,str(int(x)),ha='center',color='white' if x>18 else 'black')
 r=rows('calib');f.plot([0,1],[0,1],':');f.plot(vec(r,'p'),vec(r,'hit'),'o-');f.set(xlabel='Predicted probability',ylabel='Observed hit rate')
 r=rows('reliability');g.plot(vec(r,'coverage'),1-np.array(vec(r,'precision')),'o-');g.set(xlabel='Matched coverage',ylabel='Miss fraction')
 save(fig,'forest')
 fig,axs=plt.subplots(2,2,figsize=(9,5.7));a,b,c,e=axs.flat
 for k in ['v17','v21','v22']:
  r=[z for z in rows('streaks') if z['model']==k and z['group']=='All' and z['pct']]
  a.plot(vec(r,'seconds'),vec(r,'pct'),'o-',label=k)
 a.set(xlabel='Rolling duration (s)',ylabel='Held windows (%)');a.legend()
 for k in ['v17','v22']:
  r=[z for z in rows('hazard') if z['model']==k and int(z['index'])<20 and int(z['risk'])]
  b.step(vec(r,'index'),np.cumprod(1-np.array(vec(r,'failed'))/vec(r,'risk')),label=k)
 b.set(xlabel='Required step',ylabel='Prefix survival');b.legend()
 r=rows('scale');c.bar(vec(r,'links'),vec(r,'seconds'),width=8);c.set(xlabel='Link count bin start',ylabel='Seconds per clip')
 r=rows('forensic_summary')[0];v=np.array([[1369,117],[2800,39]])
 assert [int(r[k]) for k in ['miss','won','lost','retained']]==list(v.flat)
 e.imshow(v,aspect='auto',cmap='Oranges');e.set_xticks([0,1],['After miss','After hit']);e.set_yticks([0,1],['Before miss','Before hit'])
 for (i,j),x in np.ndenumerate(v):e.text(j,i,str(x),ha='center',color='white' if x>1600 else 'black')
 save(fig,'diagnostic')
if __name__=='__main__':build()
