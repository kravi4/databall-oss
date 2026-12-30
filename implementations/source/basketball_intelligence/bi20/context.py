from analyst import *
db=connect();q=db.execute
rr=q(f"from '{out}/search.parquet'").df()
cases=[('top negative rim',0),('top positive rim',0),('top reversal rim',0),('top dunk',0),('top cut',0),('top lob',0),('top layup',0),('Castle with Wembanyama dunks 2026',0),('Chris Paul to James Harden rim 2018',0)]
A=plan(rr,'top positive rim')[1];B=plan(rr,cases[-1][0])[1]
assert A.j==B.j and A.team==B.team and A.season==B.season
rows=[]
for text,_ in cases:
 x=plan(rr,text)[1];prepare(db,x.season)
 ev,ms,ci=recount(db,x)
 a=q("select game_id,control,arm,k,period_no,five from arms").df()
 a=a.merge(ev.groupby(['game_id','control'])[x.metric].sum().rename('events').reset_index(),how='left',on=['game_id','control'])
 a.events=a.events.fillna(0)
 a['rest']=a.five.map(lambda v:tuple(sorted(int(t) for t in v if t not in [x.i,x.j])))
 # require two common teammates chosen by ID (different from exact random swaps)
 a['two']=a.rest.map(lambda s:s[:2])
 a['quarter']=a.period_no.clip(upper=5)
 a['other']=a.five.map(lambda v:(B.i if x.i==A.i else A.i) in v)
 for label,extra in [('parent',[]),('period',['quarter']),('two',['two']),('other',['other'])]:
  if label=='other' and x.id not in [A.id,B.id]:continue
  g=a.groupby(['game_id','k']+extra+['arm']).events.agg(['size','sum']).unstack().dropna()
  m=g['size'].min(axis=1)
  v=(g['sum'][1]/g['size'][1]-g['sum'][0]/g['size'][0])*m
  w=m.groupby(level=0).sum()
  effective=w.sum()**2/(w*w).sum() if len(w) else 0
  minimum=g['size'].sum().min()
  ok=minimum>=200 and len(w)>=10 and effective>=8
  rate=v.sum()/m.sum()*100 if ok else np.nan
  if label=='parent':assert np.isclose(rate,x.deltaf)
  rows.append([x.id,x.srcname,x.dstname,x.metric,label,len(w),effective,minimum,m.sum(),rate])
z=pd.DataFrame(rows,columns='id source recipient metric match games ess min_arm mass difference'.split())
z.to_csv(out/'context.csv',index=False)
print(z.round(3).to_string(index=False))
