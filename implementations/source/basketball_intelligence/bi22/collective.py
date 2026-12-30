from base import *
fields='total shots throws losses src rec fta fga credited'.split()
q(f"""create table t as select id,game_id,opp,sum(m)/2 mass,
{','.join(f'sum((2*arm-1)*{k}*m/n) {k}' for k in fields)}
from '{d}/team*.parquet' group by all;
copy (from t order by all) to '{d}/games.parquet' (format parquet);
copy (select o.*,100*dp/mass rate from '{d}/others*.parquet' o join ids using(id) order by id,pid) to '{d}/displacement.csv' (header)""")
g=q("from t order by id,game_id").df()
assert not g.duplicated(['id','game_id']).any()
ids=pd.read_csv(v/'ids.csv').set_index('id')
m=g.groupby('id').mass.sum()
np.testing.assert_allclose(m,ids.mass)
g['others']=g.credited-g.src-g.rec;g['residual']=g.total-g.credited;g['peers']=g.total-g.rec
z=pd.DataFrame(index=ids.index)
for k in fields+['others','residual','peers']:
 z[k]=100*g.groupby('id')[k].sum()/m
 e=100*g[k]-g.mass*g.id.map(z[k]);n=g.groupby('id').size()
 z[k+'_se']=np.sqrt(e.pow(2).groupby(g.id).sum()*n/(n-1))/m
np.testing.assert_allclose(z.rec,ids.m01,atol=1e-6)
np.testing.assert_allclose(z.fga,ids.m02,atol=1e-6)
r=pd.read_csv(d/'displacement.csv').groupby('id').rate.sum()
np.testing.assert_allclose(z.others,r,atol=1e-6)
np.testing.assert_allclose(z.total,z.src+z.rec+z.others+z.residual,atol=1e-6)
z['complementary']=(z.rec>0)&(z.peers>0);z['offset']=(z.rec>0)&(z.total<=0)
z['opponents']=g.groupby('id').opp.nunique()
save(z.reset_index(),'collective')
print(z.complementary.sum(),z.offset.sum(),z.residual.abs().max())
print(z.loc[[49781,8195,42947,27792,9686,8153],['src','rec','others','total','total_se','fta','fga']])
