import csv, numpy as np
from pathlib import Path
def rows(k):return list(csv.DictReader(open('results/'+k+'.csv')))
def save(k,h,r):
 with open('results/'+k+'.csv','w') as f:
  w=csv.writer(f);w.writerow(h);w.writerows(r)
a=rows('events')
b=[abs(float(r['unique_error_ms'])) for r in a if r['unique_error_ms']]
save('time_hist',['ms','n'],zip([0,200,500,1000,2000],np.histogram(b,[0,200,500,1000,2000,np.inf])[0]))
a=rows('performance')
save('scale',['links','seconds','clips'],[(j,np.mean(q),len(q)) for j in range(0,110,10) if (q:=[float(r['seconds']) for r in a if j<=int(r['links'])<j+10])])
a=rows('observations')
save('calib',['p','hit','n'],[(np.mean([float(r['prob']) for r in q]),np.mean([int(r['hit']) for r in q]),len(q)) for j in range(10) if (q:=[r for r in a if j<=10*float(r['prob'])<j+1])])
a=rows('breaks')
save('heat',['group','reason','count'],[(g,c,sum(r['model']=='v22' and r['ref']==g and r['reason']==c for r in a)) for g in ['SportVU','Game Pulse'] for c in ['position','missing','boundary','held']])
