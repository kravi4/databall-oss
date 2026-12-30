from base import *
# Condition on identical other four and game. Split off-side exposure among
# compatible replacements before matching so a control never gets reused.
cases=pd.read_csv(parent/'recounts.csv')[['id']].drop_duplicates()
db.register('cases',cases)
q(f"""create table a as select id,team,game_id,control,five,i,j,pts,list_contains(five,i) present from cases join ids using(id)
 join (select season,game_id,control,team,five,comp,tier,pts from live join '{old}/keys*.parquet' using(game_id,control) where keep and complete) using(season,team,comp,tier) where list_contains(five,j);
create table onside as select id,game_id,list_filter(five,lambda s:s<>i) core,count(*) n1,sum(pts) points1 from a where present group by all;
create table cand as select id,game_id,control,pts,pid,list_filter(five,lambda s:s<>pid) core from (select *,unnest(five) pid from a where not present) where pid<>j;
create table valid as select *,1./count(*) over(partition by id,game_id,control) w from cand join onside using(id,game_id,core);
create table swap as select id,game_id,core,n1,points1,sum(w) n0,sum(w*pts) points0,least(n0,n1) m from valid group by id,game_id,core,n1,points1;
copy (select id,game_id,core,n0,n1,m,points0,points1 from swap order by all) to '{d}/swaps.parquet' (format parquet)""")
assert not q('select id,game_id,control from valid group by all having abs(sum(w)-1)>1e-8').fetchone()
x=q("""with g as (select id,game_id,sum(m) mass,sum(m*(points1/n1-points0/n0)) diff,sum(n1) a,sum(n0) b from swap group by all)
select id,count(*) games,sum(mass) overlap_mass,sum(mass)^2/sum(mass^2) ess,min_arm,100*sum(diff)/sum(mass) rate from g group by id order by id""".replace('min_arm','least(sum(a),sum(b)) min_arm')).df()
x=cases.merge(x,how='left',on='id')
x['supported']=(x.games>=10)&(x.ess>=8)&(x.min_arm>=200)
x.loc[~x.supported,'rate']=np.nan
save(x,'swaps');print(x.to_string(index=False))
for p in sorted(d.glob('case-*/report.md')):
 r=x[x.id==int(p.parent.name.split('-')[1])].iloc[0]
 t=f'Exact four-player matching retained {r.overlap_mass:.1f} weighted controls per arm across {r.games:.0f} games. ' if r.games>0 else 'No compatible replacement. '
 t+=f'Team contrast {r.rate:+.2f} per 100.' if r.supported else 'Team estimate withheld for insufficient support.'
 body=p.read_text().split('\n## Replacement check')[0]
 p.write_text(body+'\n## Replacement check\n\n'+t+'\n')
