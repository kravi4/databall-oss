from pathlib import Path
import hashlib,json,csv,os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if os.environ.get('BI22_PRIVATE')!='owner-session':raise PermissionError
d=Path('../../var/basketball_intelligence/bi22-v1')
lib=Path('../../papers/069-collective')
def read(n):return list(csv.DictReader((d/(n+'.csv')).open()))
def save(f,n):
 f.savefig(lib/(n+'.pdf'),metadata={'CreationDate':None});f.savefig(lib/'materials'/(n+'.png'),dpi=150);plt.close(f)
a=read('retrieval')[:24]
f,ax=plt.subplots(figsize=(7,2.6),layout='constrained')
for j,l,c in [(0,'Direct credits','#167064'),(1,'Adaptive','#b88946'),(2,'Probability','#255299'),(3,'BI20','#8f748c')]:
 ax.plot(range(4),[100*float(r['precision']) for r in a[j::6]],marker='o',label=l,color=c)
ax.set(xticks=range(4),xticklabels=[10,50,100,500],ylabel='Practical repeats (%)',xlabel='Positive leads retained')
ax.spines[['top','right']].set_visible(False);ax.legend(ncol=2,frameon=False,fontsize=8)
save(f,'diagnostic')
t={int(r['id']):r for r in read('collective')}
u={int(r['id']):r for r in read('swap_intervals')}
keys=[49781,8195,42947,27792,9686,8153]
labels=['Wembanyama / Castle','Green / Iguodala','Green / Kuminga','Conley / Gobert','Harden / Capela','Smart / Bradley']
f,ax=plt.subplots(figsize=(7,2.9),layout='constrained')
rows=[]
for n,i in enumerate(keys):
 for j,(g,k,se,l,c) in enumerate([(t,'total','total_se','Role matched','#156659'),(u,'rate','se','Same four','#b74d27')]):
  if i in g:ax.errorbar(float(g[i][k]),n+j*.24,xerr=1.96*float(g[i][se]),fmt='o',color=c,capsize=2,label=l if not n else None)
 rows.append(' & '.join([labels[n]]+[f'{float(t[i][k]):+.2f}' for k in ['src','rec','others','total']])+r'\\')
ax.set(yticks=range(6),yticklabels=labels,xlabel='Team points per 100 matched offensive controls')
ax.axvline(0,color='grey',lw=.7);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.2),ncol=2,frameon=False)
ax.spines[['top','right','left']].set_visible(False)
save(f,'forest')
(lib/'table.tex').write_text('\n'.join(rows)+'\n')
(lib/'materials/experimental_log.md').write_text('# Private BI22\n\n'+'\n'.join((d/(x+'.csv')).read_text() for x in ['retrieval','annual','transfer','paired']))
assert len(t)==23075 and len(u)==12 and sum(int(x['offset']) for x in read('annual'))==4772
assert [x['hits'] for x in a[6:9]]==['31','19','30']
pins={}
for p in [*d.rglob('*'),*Path('.').glob('*.py'),*Path('.').glob('*.sh'),Path('protocol.md'),Path('decision.md'),Path('pre.sha256'),Path('../../papers/evidence69.py'),Path('../bi21/SHA256SUMS'),Path('../boston/v1/claims.csv'),Path('../../papers/068-scout/evidence.json'),Path('../../papers/065-discovery/evidence.json')]:
 if p.is_file():
  with p.open('rb') as fp:pins[str(p.resolve().relative_to(Path('../..').resolve()))]=hashlib.file_digest(fp,'sha256').hexdigest()
(lib/'evidence.json').write_text(json.dumps(pins,indent=2,sort_keys=True))
print(len(pins),'evidence pins')
