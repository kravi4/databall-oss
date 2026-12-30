from pathlib import Path
import hashlib,json,csv,os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if os.environ.get('BI21_PRIVATE')!='owner-session':raise PermissionError
d=Path('../../var/basketball_intelligence/bi21-v1')
lib=Path('../../papers/068-scout')
def read(n):return list(csv.DictReader((d/n).open()))
def save(fig,n):
 fig.savefig(lib/(n+'.pdf'),metadata={'CreationDate':None});fig.savefig(lib/'materials'/(n+'.png'),dpi=160);plt.close(fig)
a=read('retrieval.csv')
z=read('recounts.csv')
assert len(z)==21 and len(a)==24
assert [int(x['hits']) for x in a if x['k']=='50']==[23,29,32,22,23,23]
assert [int(x['hits']) for x in read('posthoc.csv')]==[6,31,59,219]
assert round(float(next(t for t in z if t['id']=='49781')['combined']),2)==2.03
labels=['BI20','Magnitude','Probability','Novelty','Equal','Adaptive']
f,ax=plt.subplots(figsize=(7,2.65),layout='constrained')
for j,(lab,c) in enumerate(zip(labels,['#223451','#94999f','#007a64','#9d5f95','#c07040','#206caa'])):
 s=a[j::6]
 ax.plot(range(4),[float(x['precision'])*100 for x in s],label=lab,color=c,marker='o')
ax.set(xticks=range(4),xticklabels=[10,50,100,500],xlabel='Number of leads retained',ylabel='Practical repeats (%)')
ax.legend(loc='upper right',frameon=False,ncol=2,fontsize=8)
ax.spines[['top','right']].set_visible(False)
save(f,'diagnostic')
f,ax=plt.subplots(figsize=(7,2.45),layout='constrained')
items=[8153,8195,42947,27792,9686,49781,24659]
for j,k in enumerate(items):
 t=next(t for t in z if int(t['id'])==k)
 x,y=float(t['combined']),float(t['held'])
 ax.plot([x,y],[j,j],color='#a9b9ba')
 ax.scatter(x,j,color='#007a64',label='Combined' if not j else None)
 ax.scatter(y,j,color='#bf502a',marker='D',label='Held' if not j else None)
ax.axvline(0,color='gray',lw=.7)
ax.set(yticks=range(7),yticklabels=['Smart / Bradley','Green / Iguodala','Green / Kuminga','Conley / Gobert','Harden / Capela','Wembanyama / Castle','Portis / Antetokounmpo'],xlabel='Recorded events per 100')
ax.legend(frameon=False,loc='upper left',fontsize=8)
ax.spines[['top','right','left']].set_visible(False)
save(f,'forest')
(lib/'table.tex').write_text('\n'.join(' & '.join([lab,s['breadth'],s['hits'],s['reverse'],f"{float(s['ndcg']):.3f}"])+r'\\' for lab,s in zip(labels,a[6:12])))
(lib/'materials/experimental_log.md').write_text('# Local BI21 retrospective retrieval\n\n'+(d/'retrieval.csv').read_text()+'\nNext-year and held errors\n\n'+(d/'loss.csv').read_text())
pins={}
for p in [*d.rglob('*'),*Path('.').glob('*.py'),*Path('.').glob('*.sh'),Path('protocol.md'),Path('decision.md'),Path('pre.sha256'),Path('../../papers/evidence68.py'),Path('../bi20/SHA256SUMS'),Path('../boston/v1/claims.csv'),Path('../bi20/analyst_inputs.json'),*Path('../../var/basketball_intelligence/study060-r1').glob('pairs*.parquet')]:
 if p.is_file():
  with p.open('rb') as fp:pins[str(p.resolve().relative_to(Path('../..').resolve()))]=hashlib.file_digest(fp,'sha256').hexdigest()
(lib/'evidence.json').write_text(json.dumps(pins,indent=2,sort_keys=True))
print('pins',len(pins))
