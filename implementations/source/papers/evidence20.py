from pathlib import Path
import csv,hashlib,json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
def build():
 d=Path(__file__).resolve().parent/'014-video';t=d/'tables';files=sorted(t.glob('*'))
 (d/'evidence.json').write_text(json.dumps({str(p.relative_to(d.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
 (d/'materials/experimental_log.md').write_text('# V20 research exhibits\n\n'+'\n'.join('## '+p.stem+'\n\n    '+p.read_text().replace('\n','\n    ') for p in files))
 def read(k):
  with (t/(k+'.csv')).open() as f:return list(csv.DictReader(f))
 allrows={r['model']:r for r in read('scores') if r['group']=='All'}
 assert len(allrows)==41
 for r in allrows.values():assert int(r['eligible'])==68670 and int(r['spans'])==80
 def item(k):
  r=allrows[k]
  return ' & '.join([k.upper(),r['started'],r['success'],r['hits'],r['issued'],*['%.2f'%float(r[a]) for a in ['recall_pct','precision_pct']]])+chr(92)*2
 (d/'comparison.tex').write_text('\n'.join(item(k) for k in ['v14','v15','v16','v17','v18','v19','B','C','D','E','F','v20','BCDEstrict']))
 a=allrows['v20'];b=allrows['v17']
 (d/'abstractresult.tex').write_text('The combined system retains '+a['success']+' complete trajectories compared with '+b['success']+' for V17. Its issued precision is %.2f percent. The seven games are development material. No new independent broadcast test supports deployment.'%float(a['precision_pct']))
 def done(k):
  plt.tight_layout();plt.savefig(d/(k+'.pdf'),metadata={'CreationDate':None});plt.savefig(d/'materials/figures'/(k+'.png'),dpi=150);plt.close()
 fig,ax=plt.subplots(figsize=(6,2.8));keys=['B','C','D','E','F','v20','BCDEstrict']
 vals=[int(allrows[k]['hits'])-int(b['hits']) for k in keys]
 ax.barh(['Masks','Camera','Identity','Timing','Gate','Joint','Strict'],vals,color=['#0a7766' if v>=0 else '#a03e2a' for v in vals])
 ax.axvline(0,color='black',lw=.8);ax.set_xlabel('Change in correct positions versus V17');done('forest')
 fig,ax=plt.subplots(figsize=(6,2.7))
 for m,c in [('v17','#25374f'),('v18','#b74d30'),('v20','#077469')]:
  z=[r for r in read('streaks') if r['model']==m and r['group']=='All' and r['pct']]
  ax.plot([float(r['seconds']) for r in z],[float(r['pct']) for r in z],label=m.upper(),color=c,marker='o')
 ax.set(xlabel='Window length in seconds',ylabel='Continuous success (%)');ax.legend(frameon=False);done('diagnostic')
if __name__=='__main__':build()
