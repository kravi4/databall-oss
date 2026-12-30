from verify20 import rows
from links import dump
raw=rows('raw');total=sum(float(r['seconds']) for r in rows('performance'))
out=[]
for k,n in [('20s',1/360),('game',1)]+[(r['season'],int(r['schedule'])) for r in rows('population')]+[('full',sum(int(r['schedule']) for r in rows('population')))]:
 out.append(dict(group=k,games=n,cached_h=n*total/840,**{r['model']+'_h':n*2*float(r['seconds'])/30.063981 for r in raw}))
dump('cost',out)
