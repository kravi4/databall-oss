import csv
from pathlib import Path
def rows(s):return list(csv.DictReader(open('results/'+s+'.csv')))
r=rows('resources')[0]
with open('results/cost.csv','w') as f:
 w=csv.writer(f);w.writerow(['population','games','clips','cached_hours','archived_feature_hours'])
 for k,n in [('clip',1/360),('game',1)]+[(s['season'],int(s['schedule'])) for s in rows('population')]+[('twelve',sum(int(s['schedule']) for s in rows('population')))]:
  w.writerow([k,n,n*360,*[float(r[t])*n/840 for t in ['seconds','native20']]])
