from base import *
from scipy.special import ndtr
from scipy.optimize import minimize
# One integer count for each game, role stratum and side. Parameterize
# the on/off log-rate ratio symmetrically around the latent midpoint.
def fit(x,y,prior):
 a=x.arm.to_numpy()-.5;n=x.n.to_numpy(float)
 rate=(y.sum()+.5)/n.sum()
 def codes(cols):return x.groupby(cols,sort=True).ngroup().to_numpy()
 t=codes(['id'])
 groups=[codes(['comp','tier','k']),codes(['j']),t,codes(['i']),t]
 sizes=[g.max()+1 for g in groups];edges=np.cumsum([0]+sizes)
 reg=np.repeat(1/np.square([.4,1.25,.35,.18,prior]),sizes)
 def add(b):
  return sum(b[h+g] for h,g in zip(edges,groups[:3]))+a*(b[edges[3]+groups[3]]+b[edges[4]+t])
 def reduce(z):
  return np.concatenate([np.bincount(g,z if l<3 else z*a,minlength=sizes[l]) for l,g in enumerate(groups)])
 def solve(phi,start):
  scale=(reg+np.maximum(1,abs(reduce(n*rate))))**-.5
  def loss(p):
   b=p*scale; eta=add(b); mu=n*rate*np.exp(eta)
   f=((y+1/phi)*np.log1p(phi*mu)-y*eta).sum()+.5*(reg*b*b).sum()
   return f,scale*(reduce((mu-y)/(1+phi*mu))+reg*b)
  res=minimize(loss,start/scale,jac=True,method='L-BFGS-B',options=dict(ftol=1e-10,maxiter=300))
  assert res.success,res.message
  return res.x*scale
 b=solve(.1,np.zeros(edges[-1]));mu=n*rate*np.exp(add(b))
 phi=np.clip((((y-mu)**2-y).sum()/np.square(mu).sum()),.005,3)
 b=solve(phi,b);mu=n*rate*np.exp(add(b))
 # Conditional 2x2 block for pair midpoint and contrast. Shared effects fixed.
 inf=mu/(1+phi*mu);u=np.bincount(t,inf);w=np.bincount(t,inf*a)
 h=u+.35**-2;z=u/4+prior**-2;det=h*z-w*w
 theta=b[edges[3]+groups[3]]+b[edges[4]+t]
 mid=mu/n*np.exp(-a*theta)
 mass=x.m.to_numpy()
 r=100*np.bincount(t,mid*mass)/np.bincount(t,mass)
 ii=np.unique(t,return_index=True)[1]
 theta=theta[ii]
 out=pd.DataFrame(dict(id=x.id.to_numpy()[ii],theta=theta,sigma=np.sqrt(h/det),scale=r,phi=phi,prior=prior))
 out['nb']=2*r*np.sinh(theta/2)
 deriv=r*np.cosh(theta/2)
 out['sd']=np.sqrt((out.nb**2*z+deriv**2*h-2*out.nb*deriv*w)/det)
 out['plus']=ndtr(theta/out.sigma)
 out['lfsr']=np.minimum(out.plus,1-out.plus)
 return out,b
if __name__=='__main__':
 rows=[];states={}
 for year in range(2015,2027):
  x=q(f"from '{d}/cell{year}.parquet' where fold<6 order by id,game_id,k,arm").df()
  for k in metrics:
   if year==2015 and k=='cut':continue
   r,b=fit(x,x[k].to_numpy(float),dict(rim=.25,dunk=.45,lob=.65,layup=.35,cut=.45)[k])
   r['metric']=k;rows.append(r);states[str(year)+k]=b
  print(year,flush=True)
 save(pd.concat(rows),'posterior')
 np.savez(d/'state.npz',**states)
