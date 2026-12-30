from base import *
q(f"""create view c as from '{d}/cell*.parquet';
create view ev as from '{v}/events*.parquet';
create table totals as select id,game_id,arm,sum(m) mass,sum(attempts*m/n) att,sum(points*m/n) fg,sum(quality*m/n) exppts,sum(if(arm=1,p1,p0)*m/n) pts from c group by all;
create table value as select id,arm,case when lob then 'lob' when dunk then 'dunk' when cut then 'cut' when layup then 'marked' when rim then 'rim' else 'other' end channel,sum(w) a,sum(hit*v*w) sc,sum(pneutral*v*w) neutral from ev group by all""")
x=q("from value order by all").df()
g=q("from totals order by id,game_id,arm").df()
assert not g.duplicated(['id','game_id','arm']).any()
b=g.groupby(['id','arm']).sum(numeric_only=True)
np.testing.assert_allclose(b[['att','fg','exppts']],x.groupby(['id','arm'])[['a','sc','neutral']].sum().reindex(b.index,fill_value=0),atol=1e-6)
assert (b.pts>=b.fg-1e-6).all()
x=x.set_index(['id','channel','arm']).unstack().fillna(0)
def col(k,a):return x[k,a]
a=x.index.get_level_values(0)
m=b.mass.unstack()[0]
np.testing.assert_allclose(m,b.mass.unstack()[1])
x.columns=[u+str(t) for u,t in x.columns]
x=x.reset_index()
x['mass']=m.loc[a].values
x['base_value']=(x.sc0/x.a0).fillna(0)
x['allocation']=100*(x.a1-x.a0)*x.base_value/x.mass
x['conversion']=100*(x.sc1-x.a1*x.base_value)/x.mass
x['unknown']=x.a0==0
x['unsupported']=x.conversion*x.unknown
x['conversion']-=x.unsupported
save(x,'components')
z=x.groupby('id')[['allocation','conversion','unsupported']].sum().reindex(m.index,fill_value=0)
for k in ['pts','att','fg','exppts']:
 w=b[k].unstack();z[k]=100*(w[1]-w[0])/m
z['residual']=z.pts-z.fg
z['finishing']=z.fg-z.exppts
for k in ['pts','fg','exppts','att']:
 h=g.pivot(index=['id','game_id'],columns='arm',values=k)
 j=g[g.arm==0].set_index(['id','game_id']).mass
 r=100*(h[1]-h[0])-j*z[k]
 n=r.groupby(level=0).size()
 z[k+'_se']=np.sqrt(r.pow(2).groupby(level=0).sum()*n/(n-1))/m
np.testing.assert_allclose(z.pts,z.allocation+z.conversion+z.unsupported+z.residual,atol=1e-7)
ids=pd.read_csv(v/'ids.csv').set_index('id')
np.testing.assert_allclose(z.pts,ids.m01,atol=1e-7)
np.testing.assert_allclose(z.att,ids.m02,atol=1e-7)
save(z.reset_index(),'value')
