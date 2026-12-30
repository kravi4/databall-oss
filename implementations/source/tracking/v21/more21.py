"""Post-score descriptive diagnostics. No inference imports these results."""
from verify20 import rows
from features21 import *
from scipy.stats import norm
def main():
 s=rows('observations');tab=[]
 for by in ('speed_bin','source','team','season'):
  groups=defaultdict(list)
  for r in s:
   g=r.get(by,r['n'][0] if by=='team' else '20'+r['clip'][3:5])
   groups[g].append(float(r['error']))
  for k,v in groups.items():
   x=np.array(v);tab.append(dict(axis=by,key=k,n=len(x),hit_rate=np.mean(x<=5),p95=np.quantile(x,.95)))
 dump('strata',tab)
 a=rows('events');out=[]
 for k in ['unique_error_ms','nearest_oracle']:
  x=np.array([abs(float(r[k])) for r in a if r[k]])
  out.append(dict(model=k,n=len(x),pool=len(a),median=np.median(x),p90=np.quantile(x,.9),p95=np.quantile(x,.95)))
 dump('timing',out)
 # Empirical hazards count the first failure only.
 res=[]
 for k in ('v17','v21','BCF','strict'):
  z=[r for r in rows('spans') if r['model']==k]
  for i in range(max(int(r['samples']) for r in z)):
   risk=sum(int(r['samples'])>i and (int(r['first_break'])<0 or int(r['first_break'])>=i) for r in z)
   if risk:res.append(dict(model=k,index=i,risk=risk,failed=sum(int(r['first_break'])==i for r in z)))
 dump('hazard',res)
 out=[]
 for tag in ['v17','v21','BCF','strict']:
  data=[r for r in rows('games') if r['model']==tag and int(r['spans'])]
  w=np.array([int(r['spans']) for r in data])
  out.append(dict(model=tag,clusters=len(w),kish=w.sum()**2/(w@w),held=sum(int(r['success']) for r in data)))
 dump('effective',out)
 data=rows('performance');flow=rows('visual')
 dump('resources',[dict(clips=len(data),frames=sum(int(r['frames']) for r in flow),seconds=sum(float(r['seconds']) for r in data),native20=sum(float(r['seconds']) for r in flow),proposed=sum(int(r['candidates']) for r in data),changed=sum(int(r['swaps']) for r in data),fills=sum(int(r['fills']) for r in data),gaps=sum(int(r['gaps']) for r in data))])
 b=[r for r in rows('breaks') if r['model']=='v21'];dump('failure_total',[dict(cause=k,n=v) for k,v in Counter(r['reason'] for r in b).items()])
if __name__=='__main__':main()
