"""All data here are evaluation only. Holds signs at independent game level."""
from verify20 import rows
from evaluate import m
from sensors import *
import itertools
from scipy.spatial import ConvexHull
from scipy.stats import norm
def comparison():
 games=defaultdict(Counter)
 for r in rows('clips'):
  for k in ['hits','eligible','issued','success','spans','started']:games[r['clip'][:10],r['model']][k]+=int(r[k])
 dump('games',[dict(game=g,model=k,**v) for (g,k),v in games.items()])
 tests=[]
 for k in sorted({b for g,b in games}):
  pairs=[(v,games[g,'fusion']) for (g,b),v in games.items() if b==k and v['spans']]
  d=np.array([a['success']-b['success'] for a,b in pairs])
  signs=np.array(list(itertools.product([-1,1],repeat=len(d))))
  tests.append(dict(model=k,delta=int(d.sum()),p=np.mean(abs(signs@d)>=abs(d.sum())),holm='',clusters=len(d)))
 family=sorted([r for r in tests if set(r['model'])<=set('ABCDE') or r['model']=='v27'],key=lambda r:r['p'])
 assert len(family)==31
 prev=0
 for i,r in enumerate(family):
  r['holm']=prev=max(prev,min(1,(31-i)*r['p']))
 dump('contrasts',tests)
 z=[(a['success']/a['spans']-games[g,'fusion']['success']/a['spans']) for (g,k),a in games.items() if k=='v27' and a['spans']]
 sd=np.std(z,ddof=1)
 dump('power',[dict(assumed_sd=s,observed_sd=sd,target=.05,games=max(6,math.ceil(((norm.ppf(.975)+norm.ppf(.8))*s/.05)**2))) for s in [.05,.1,.15,.2]])
if __name__=="__main__":comparison()
