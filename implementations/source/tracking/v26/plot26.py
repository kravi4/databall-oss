import matplotlib.pyplot as plt,csv,numpy as np
r=list(csv.DictReader(open('results/sample26.csv')))
f,axs=plt.subplots(2,1,figsize=(10,10))
for a,k,title in zip(axs,['g',''],['Optical reference','V26 cached model']):
 a.set(xlim=(0,94),ylim=(0,50),aspect='equal',title=title)
 a.axvline(47,color='grey',alpha=.4)
 for n in sorted(set(z['name'] for z in r)):
  rows=[q for q in r if q['name']==n]
  x,y=np.array([[float(q[k+'x']),float(q[k+'y'])] for q in rows]).T
  c='#067b76' if n.startswith('A') else '#b85525'
  a.scatter(x,y,s=8,color=c,alpha=.45);a.text(x[0],y[0],n,color=c)
  if rows[0]['h']=='0':
   q=min((s for s in r if s['h']=='0' and s['name'][0]!=n[0]),key=lambda s:np.hypot(x[0]-float(s[k+'x']),y[0]-float(s[k+'y'])))
   a.plot([x[0],float(q[k+'x'])],[y[0],float(q[k+'y'])],color='grey',alpha=.45)
 if not k:
  a.scatter([float(q['bx']) for q in r if q['bx']],[float(q['by']) for q in r if q['by']],color='orange',s=12)
f.tight_layout();f.savefig('results/trajectory26.pdf')
