import csv,json,gzip
import matplotlib.pyplot as plt
a,b=plt.subplots(1,2,figsize=(11,4))
u='0021500581_00200'
with gzip.open('runs/'+u+'.gz') as f:d=json.load(f)[0]
for k,c in [('v17','#365676'),('v21','#c05518'),('v22','#008582')]:
 if k not in d:continue
 t=[(i,x,y) for i,r in enumerate(d[k]) for n,_,x,y in r['p'] if n=='H12' and 35<=i<=55]
 b[0].plot([x for _,x,y in t],[y for _,x,y in t],'.-',label=k,color=c)
b[0].set(title='H12 • clip 0021500581_00200 • steps 35–55',xlabel='Court x (ft)',ylabel='Court y (ft)');b[0].legend()
for i,r in enumerate(csv.DictReader(open('results/manual_camera.csv'))):
 b[1].plot([0,1],[float(r['prior']),float(r['physical'])],'o-',alpha=.7,color='#a24425' if float(r['physical'])>float(r['prior']) else '#008582')
b[1].set_xticks([0,1],['Prior','Camera fit']);b[1].set(title='12 provisional landmark checks',ylabel='Reprojected court error (ft)')
a.tight_layout();a.savefig('results/diagnostic.png',dpi=140)
