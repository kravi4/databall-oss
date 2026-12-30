from pairs import *
db=connect();q=db.execute
q(f"""create view r as select * rename(team as team_id,team_1 as team) from '{out}/pair*.parquet';
create table names as from '{old}/names.csv';
copy (with obs as (select season,comp,tier,mode,count(*) candidates,countif(supported) supported,countif(shot_ok) shot_ok,
median(mass1) filter(where supported) mass,median(ess1) filter(where supported) ess,avg(z01) missing_on,avg(z00) missing_off
from r group by all)
select season,comp,tier,mode,coalesce(obs.candidates,0) candidates,coalesce(supported,0) supported,coalesce(shot_ok,0) shot_ok,mass,ess,missing_on,missing_off,t.total,t.retained,t.candidates original_candidates
from '{old}/results/coverage.csv' t cross join (select distinct mode from r) modes
left join obs using(season,comp,tier,mode) order by all) to '{out}/coverage.csv' (header);
copy (select r.*,a.player as source_name,b.player as recipient_name from r left join names a on r.season=a.season and r.i=a.pid left join names b on r.season=b.season and r.j=b.pid
where supported order by id,mode) to '{out}/directions.parquet' (format parquet)""")
assert q("select count(*),count(distinct (id,mode)) from r").fetchone()==(50786*5,50786*5)
assert not q("""from r where abs(team-others-B01)>1e-7 or abs(B01-ft100-fg100)>1e-7 or abs(quality-context-zone)>1e-7 or abs(2*eFG-quality-execution)>1e-7 or abs(TV)>1.0000001 or (not supported and team is not null) or (not shot_ok and eFG is not null)""").fetchone()
print(q("select mode,countif(supported),countif(shot_ok) from r where tier='strict' and comp='regular_season' group by all").fetchall())
print(q("select mode,sum(supported),sum(shot_ok) from r group by all").fetchall())
d=q("select * from r where mode='role' and supported order by id").df().set_index('id')
# method of moments normal-normal adjustment, no pooling across cohorts
keys=['season','comp','tier']
eb=d[keys+['i','j','team1']].copy()
for key in ['team','B01','B02','quality','execution']:
 g=d.groupby(keys)
 mu=g[key].transform('mean')
 v=d[key+'_se']**2
 tau=(g[key].transform('var')-v.groupby([d[k] for k in keys]).transform('mean')).clip(lower=0)
 w=(tau/(tau+v)).where(g[key].transform('count')>=20)
 eb[key+'_weight']=w
 eb[key+'_pooled']=mu+w*(d[key]-mu)
eb.drop(columns='team1').join(q(f"select id,team team_id from '{out}/ids.parquet'").df().set_index('id')).to_csv(out/'pooled.csv')
rng=np.random.default_rng(1801)
rows=[]
assert len(list(out.glob('focus*.npz')))==15
for f in sorted(out.glob('focus*.npz')):
 num=int(f.stem[5:])
 arr=np.load(f)['a']
 z=d.loc[num]
 assert np.allclose(arr[:,1,0],arr[:,0,0])
 w=rng.multinomial(len(arr),np.ones(len(arr))/len(arr),2000)
 boot=(w@arr.reshape(len(arr),-1)).reshape(2000,2,-1)
 m=[metrics(boot[:,side]) for side in range(2)]
 for key in ['B01','B02','quality','execution','personal','zone','context','team','others','FTA','TS','eFG','share','loss','rebounds','assist_marks','three','late','entropy']:
  if pd.isna(z[key]):continue
  v=m[1][key]-m[0][key]
  valid=v[np.isfinite(v)]
  lo,hi=np.quantile(valid,[.025,.975]) if len(valid)>=1900 else (np.nan,np.nan)
  p=np.nan
  if z.i==1641705 and key in ['quality','execution','team']:
   flips=rng.integers(0,2,(9999,len(arr)))
   new=(flips@(arr[:,1]-arr[:,0]))+arr[:,0].sum(0)
   null=metrics(arr.sum((0,1))-new)[key]-metrics(new)[key]
   assert np.isfinite(null).all()
   p=(1+sum(abs(null)>=abs(z[key])-1e-10))/10000
  rows.append([num,z.season,z.i,z.j,key,z[key+'0'],z[key+'1'],z[key],lo,hi,p,2000-len(valid)])
e=pd.DataFrame(rows,columns='id season i j metric off on delta low high p failed'.split())
p=e.p.dropna().sort_values()
assert len(p)==9
e.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(9,0,-1)))
e.to_csv(out/'examples.csv',index=False)
print(e.loc[e.p.notna()].round(4).to_string(index=False))
print(q("select mode,j,supported,shot_ok,round(mass1),round(team,2),round(B02,2) from r where season=2026 and i=1641705 and j in (1642264,1628368,1642844) and tier='strict' and comp='regular_season' order by mode,j").fetchall())
q(f"""copy (select * from r where id in (select id from '{out}/examples.csv') order by id,mode) to '{out}/comparisons.csv' (header)""")
