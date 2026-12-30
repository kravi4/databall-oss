from base import *
rows=[]
cols=metrics+['attempts','quality','points']
for year in range(2015,2027):
 x=q(f"""with opponents as (select distinct game_id,team_id team,defense_team_id opp from '{root}/bi01c-v3/ledger.parquet' where season={year})
 select c.*,opp,fold%2 as part from '{d}/cell{year}.parquet' c left join opponents using(game_id,team) order by id,game_id,k,arm""").df()
 assert x.opp.notna().all() and not x.duplicated(['game_id','id','k','arm']).any()
 assert x.game_id.nunique()==x.groupby('part').game_id.nunique().sum()
 # Out-of-game nuisance regressions, both arms per role-game cell.
 a=x[x.arm==1].reset_index(drop=True);b=x[x.arm==0].reset_index(drop=True)
 assert a[['id','game_id','k']].equals(b[['id','game_id','k']])
 def smooth(data):
  pred=pd.DataFrame(0.,index=a.index,columns=data.columns)
  for group,mass in [(['comp','tier'],0),(['comp','tier','jr','ir','k','opp'],300),(['id'],250),(['id','k'],100)]:
   def sums(keys):return data.groupby([a[t] for t in keys]).transform('sum')
   train=sums(group)-sums(group+['part'])
   pred=(train+mass*pred).div((train.n+mass).replace(0,np.nan),axis=0)
  return pred
 t=a.n+b.n
 raw=smooth(pd.DataFrame(dict(n=t,on=a.n))).on
 e=raw.clip(.05,.95)
 h1=smooth(a[cols+['n']].astype(float))[cols];h0=smooth(b[cols+['n']].astype(float))[cols]
 assert h0.notna().all().all() and e.notna().all()
 u=(a[cols]-h1.mul(a.n,axis=0)).div(e,axis=0)-(b[cols]-h0.mul(b.n,axis=0)).div(1-e,axis=0)
 def avg(z):return z.groupby(a.id).sum().div(t.groupby(a.id).sum(),axis=0)*100
 dr=avg((h1-h0).mul(t,axis=0)+u)
 diff=a[cols].div(a.n,axis=0)-b[cols].div(b.n,axis=0)
 rawdiff=avg(diff.mul(t,axis=0))
 z=dr.add_prefix('dr_').join(rawdiff.add_prefix('std_')).join(avg((h1-h0).mul(t,axis=0)).add_prefix('reg_'))
 z['clip']=((e!=raw)*t).groupby(a.id).sum()/t.groupby(a.id).sum()
 z['opponents']=a.groupby('id').opp.nunique()
 for name,w in [('on',a.n/e),('off',b.n/(1-e))]:
  w=w.groupby([a.id,a.game_id]).sum()
  z[name+'_ess']=w.groupby(level=0).sum()**2/(w*w).groupby(level=0).sum()
 if year==2015:z.loc[:,z.columns.str.endswith('_cut')]=np.nan
 rows.append(z)
save(pd.concat(rows).reset_index(),'context')
