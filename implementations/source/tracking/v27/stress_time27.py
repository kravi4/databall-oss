from links import *
from scipy.spatial.distance import cdist
D=read('fixture');base=json.load(gzip.open('baseline/predictions.json.gz'))['v17'];out=[]
for u,dat in D['data'].items():
 spans=[s for s in D['spans'] if s['hz']==5 and s['clip']==u]
 if not spans:continue
 v=json.load(gzip.open('runs/'+u+'.gz'))[0];v['v17']=base[u]
 for group in ['v27','union']:
  tags=['v27'] if group=='v27' else ['v17','v18','v24','v26']
  for s in spans:
   for n in s['ids']:
    d=[]
    for j in s['indices']:
     p=dat['labels'][j]['true'][n];fr=[]
     for offset in range(-5,6):
      i=j-2+offset
      a=[(math.dist([x,y],p),m) for t in tags for m,k,x,y in v[t][i]['p']] if 0<=i<100 else []
      fr.append([min([x for x,m in a if f(m)]+[999]) for f in [lambda m:m==n,lambda m:m[0]==n[0],lambda m:True]])
     d.append(fr)
    d=np.asarray(d)
    for h,rule in enumerate(['name','team','any']):
     for rad in [0,1,2,5]:
      same=d[:,5-rad:6+rad,h];oracle=same.min(1)
      out.append(dict(clip=u,model=group,rule=rule,radius=rad,constant=int(same.max(0).min()<=5),free=int(oracle.max()<=5),missing=int((oracle>5).sum()),n=len(oracle)))
dump('window_oracle',[dict(model=k,rule=r,radius=j,**{m:sum(a[m] for a in out if (a['model'],a['rule'],a['radius'])==(k,r,j)) for m in ['constant','free','missing','n']}) for k,r,j in sorted(set((a['model'],a['rule'],a['radius']) for a in out))])
