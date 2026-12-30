from common import *
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from scipy.linalg import solve
db=connect();q=db.execute
q(f"""create table court as select c.season,c.game_id,c.control,c.team_id,c.competition comp,c.tier_a tier,c.control_points pts,
{','.join(f'c.canonical_{side}[{n}] {side[0]}{n}' for side in ['offense','defense'] for n in range(1,6))}
from controls c join '{old}/keys*.parquet' k using(game_id,control) where k.keep;
create table edges as select d.id,d.season,d.team_id,d.comp,d.tier,d.i,d.j,d.mass1,d.B01,d.B02,d.quality,d.team,d.B01_se,p.B01_pooled
from '{parentdir}/directions.parquet' d join '{parentdir}/pooled.csv' p using(id) where d.mode='role';
copy (select e.*,f.B01 reverse, e.B01-f.B01 asymmetry,g.B01 successor
from edges e left join edges f on (f.i,f.j,f.team_id,f.season,f.comp,f.tier)=(e.j,e.i,e.team_id,e.season,e.comp,e.tier)
left join edges g on (e.i,e.j,e.team_id,e.season+1,e.comp,e.tier)=(g.i,g.j,g.team_id,g.season,g.comp,g.tier) order by e.id) to '{out}/edges.csv' (header)""")
assert q("select count(*) from court").fetchone()[0]==2656895
prior=None;rng=np.random.default_rng(1901)
for yr in range(2015,2027):
 g=q(f'from court where season={yr} order by game_id,control').df()
 cols=[s+str(i) for s in 'od' for i in range(1,6)]
 line=g[cols].to_numpy(np.int64)
 ids,ix=np.unique(line.ravel(),return_inverse=True)
 ix=ix.reshape(line.shape);ix[:,5:]+=len(ids)
 x=csr_matrix((np.ones(ix.size),(np.repeat(np.arange(len(ix)),10),ix.ravel())),shape=(len(g),2*len(ids)))
 if prior is not None:
  pred=mu+sum(pd.Series(line[:,k]).map(prior[k//5]).fillna(0).values for k in range(10))
  e=q(f"from edges where season={yr-1} and tier='strict' and comp='regular_season' order by id").df()
  lookup=pd.MultiIndex.from_frame(e[['team_id','i','j']])
  off=line[:,:5]
  uniq,block=np.unique(np.column_stack([g.team_id,np.sort(off)]),axis=0,return_inverse=True)
  weight=np.zeros((len(uniq),4))
  vals=np.column_stack([np.ones(len(e)),e.B01,e.B01_pooled.fillna(0),rng.permutation(e.B01.values)])
  for j in range(1,6):
   for k in range(1,6):
    if j==k:continue
    idx=lookup.get_indexer(pd.MultiIndex.from_arrays([uniq[:,0],uniq[:,j],uniq[:,k]]))
    use=idx>=0;weight[use]+=vals[idx[use]]
  w=weight[block.ravel()]
  g['constant']=mu;g['rapm']=pred;g['links']=w[:,0]
  for k,m in enumerate(['raw','pooled','placebo'],1):g[m]=pred+w[:,k]/400
  db.register('cases',g)
  q(f"""copy (select season,game_id,control,comp,tier,pts,links,constant,rapm,raw,pooled,placebo from cases) to '{out}/team{yr}.parquet' (format parquet)""")
  db.unregister('cases')
 mask=((g.tier=='strict')&(g.comp=='regular_season')).values
 X=x[mask];y=g.pts.values[mask].astype(float)
 means=np.asarray(X.mean(axis=0)).ravel()
 mat=(X.T@X).toarray()-len(y)*np.outer(means,means)+2000*np.eye(X.shape[1])
 beta=solve(mat,X.T@(y-y.mean()),assume_a='pos')
 mu=y.mean()-means@beta
 prior=[dict(zip(ids,v)) for v in np.split(beta,2)]
 np.savez(out/f'rapm{yr}.npz',mu=mu,ids=ids,beta=beta)
 print(yr,len(g),flush=True)
q(f"""copy (select season,comp,tier,game_id,links>0 as covered,count(*) n,
{','.join(f'sum(({k}-pts)^2) s_{k},sum({k}-pts) bias_{k}' for k in ['constant','rapm','raw','pooled','placebo'])}
from '{out}/team*.parquet' group by all order by all) to '{out}/team_losses.csv' (header)""")
