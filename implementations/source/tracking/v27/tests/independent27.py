"""Independent score and information audit, evaluation only."""
from links import *
from itertools import product
def first(z):
 for i,k in enumerate(z):
  if k is None or k!=z[0]:return i
 return -1
assert first([1,1,1])==-1 and first([1,None,1])==first([1,2,2])==1 and first([None,1])==0
D=read('fixture');base=json.load(gzip.open('baseline/predictions.json.gz'))
arms=['v17','v18','v24','v26','fusion','v27'];tot=defaultdict(Counter);counts=Counter();breaks=[];per=defaultdict(Counter);ball=Counter();post=[]
for u,data in sorted(D['data'].items()):
 v=json.load(gzip.open('runs/'+u+'.gz'))[0];v['v17']=base['v17'][u]
 tracks={k:[{a:(b,x,y) for a,b,x,y in f['p']} for f in v[k]] for k in arms}
 table={};stats=np.load('experiments/'+u+'.npz');q=stats['lag']
 assert np.isclose(q.sum(),1) and np.isfinite(q).all()
 for state in json.loads(str(stats['hyp'])).values():
  for i,n,cols,a,accept in state:assert np.allclose(np.sum(a,1),1) and len(set(cols))==len(cols)
 post.append(dict(clip=u,offset_ms=q@np.arange(-4,4)*200,entropy=-q@np.log(q+1e-12)))
 for j,l in enumerate(data['labels']):
  if not l:continue
  if j>=2:
   for k in arms:tot[k]['issued']+=len(tracks[k][j-2])
  for n,(x,y) in l['true'].items():
   bits=''
   for k in arms:
    val=tracks[k][j-2].get(n) if j>=2 else None
    hit=val is not None and (val[1]-x)**2+(val[2]-y)**2<=25
    table[j,n,k]=val[0] if hit else None;bits+=str(int(hit));tot[k]['eligible']+=1;tot[k]['hits']+=int(hit)
   counts[bits[:4]]+=1
   table[j,n,'union']=n if '1' in bits[:4] else None
   table[j,n,'perfect']=n
  if l.get('ball') and j>=2:
   b=v['v27'][j-2];mode=b['regime'];ball[mode,'n']+=1
   if b['b']:ball[mode,'hits']+=int(math.dist(b['b'][:2],l['ball'][:2])<=5)
 for s in D['spans']:
  if s['clip']!=u or s['hz']!=5:continue
  for n in s['ids']:
   for k in arms+['union','perfect']:
    z=[table[j,n,k] for j in s['indices']];f=first(z);tot[k]['success']+=int(f<0);tot[k]['started']+=int(f!=0);per[k][u[:10]]+=int(f<0)
    breaks.append(dict(model=k,clip=u,poss=s['id'],player=n,samples=len(z),first_break=f))
tot['union']['eligible']=sum(counts.values());tot['union']['hits']=sum(counts.values())-counts['0000'];tot['perfect']['eligible']=tot['perfect']['hits']=sum(counts.values())
dump('independent',[dict(model=k,**{p:tot[k][p] if p!='issued' or k in arms else '' for p in ['eligible','hits','issued','success','started']}) for k in arms+['union','perfect']])
dump('overlap',[dict(pattern=p,n=counts[p]) for p in sorted(counts)])
dump('held_audit',breaks);dump('alignment27',post)
dump('ball_modes',[dict(mode=m,n=ball[m,'n'],hits=ball[m,'hits']) for m in sorted({m for m,k in ball})])
assert tot['perfect']['success']==80
for r in csv.DictReader(open('results/scores.csv')):
 if r['group']=='All' and r['model'] in arms:assert all(int(r[h])==v for h,v in tot[r['model']].items())
idx={(r['model'],r['clip'],r['poss'],r['player']):int(r['first_break']) for r in csv.DictReader(open('results/spans.csv'))}
for r in breaks:
 if r['model'] in arms:assert idx[r['model'],r['clip'],r['poss'],r['player']]==r['first_break']
haz=[]
for k in arms+['union']:
 s=[r for r in breaks if r['model']==k];surv=1.
 for j in range(max(r['samples'] for r in s)):
  risk=sum(r['samples']>j and (r['first_break']<0 or r['first_break']>=j) for r in s);fail=sum(r['first_break']==j for r in s)
  if not risk:break
  surv*=1-fail/risk;haz.append(dict(model=k,step=j,seconds=j/5,risk=risk,fail=fail,survival=surv,hazard=fail/risk))
dump('hazard27',haz)
results=[]
for k in arms[:-1]:
 delta=np.array([per['v27'][g]-per[k][g] for g in per[k]])
 p=np.mean(np.abs(np.array(list(product([-1,1],repeat=len(delta))))@delta)>=abs(sum(delta)))
 results.append(dict(control=k,net=sum(delta),clusters=len(delta),p=p,adjusted=min(1,p*(1 if k in ['v17','fusion'] else 3))))
dump('paired27',results)
print('Independent 480 spans and six score rows matched')
