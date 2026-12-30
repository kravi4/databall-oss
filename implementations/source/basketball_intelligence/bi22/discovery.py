from base import *
x=pd.read_csv(parent/'investigations.csv',low_memory=False)
x=x[x.adaptive.notna()&(x.delta>0)].merge(pd.read_csv(parent/'direct.csv'),how='left',on=['id','metric'])
assert x.direct_order.count()==5511
assert x[x.direct_order<=50].hit.sum()==31
rng=np.random.default_rng(2222)
draw=rng.multinomial(12,np.ones(12)/12,10000)
def boot(g):
 a=g.groupby('season').hit.agg(['sum','size']).reindex(range(2015,2027),fill_value=0)
 return (draw@a['sum'])/np.maximum(1,draw@a['size'])
res=[];cases=[]
for label,p in [('positive',x),('credited',x.dropna(subset=['direct_order']))]:
 for n in [10,50,100,500]:
  ref=boot(p.nsmallest(n,'direct_order'))
  for key in ['direct_order','adaptive','bare','overall','mag_rank','global_nb']:
   g=p.nsmallest(n,key);w=1/np.log2(np.arange(n)+2)
   res.append([label,n,key,g.metric.nunique(),g.hit.sum(),g.hit.mean(),w@g.hit/w.sum(),g.flip.sum(),*np.quantile(ref-boot(g),[.025,.975])])
   if n==500:cases.append(g[['season','tier','comp','metric','id','hit','flip']].assign(sample=label,method=key,rank=np.arange(1,n+1)))
a=pd.DataFrame(res,columns='sample k method channels hits precision ndcg reverse lower upper'.split())
save(a,'retrieval');save(pd.concat(cases),'leads')
print(a[a.k==50].round(3).to_string(index=False))
q(f"""create table g as select season,team,comp,tier,passer i,j,count(*) credits,count(distinct game_id) games,sum(dunk) dunks,sum(lob) lobs,sum(cut) cuts
 from '{v}/shots.parquet' where passer is not null group by all;
 create table network as with a as (select *,sum(credits) over(partition by season,team,comp,tier,i) s,sum(credits) over(partition by season,team,comp,tier,j) t,sum(credits) over(partition by season,team,comp,tier) n from g),
 b as (select *,credits/s prob,credits*n/(s*t) lift,credits-s*t/n excess from a)
 select *,-sum(prob*ln(prob)) over(partition by season,team,comp,tier,i) entropy,sum(prob*prob) over(partition by season,team,comp,tier,i) hhi from b;
 copy (from network order by all) to '{d}/network.parquet' (format parquet)""")
assert not q('select season,team,comp,tier,i from network group by all having abs(sum(prob)-1)>1e-8').fetchone()
print(q('select count(*),sum(credits),countif(games>=3) from network').fetchone())
