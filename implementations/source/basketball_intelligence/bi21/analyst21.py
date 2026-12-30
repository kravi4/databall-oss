from base import *
import sys
sys.path.insert(0,'../bi20')
from analyst import plan,registry
from verify import recount,prepare
q(f"""create view controls as from '{root}/bi01c-v3/ledger.parquet';create view links as from '{root}/bi01a-v1/links.parquet'""")
r=pd.read_csv(d/'investigations.csv').merge(pd.read_csv(d/'direct.csv'),how='left',on=['id','metric'],validate='1:1')
ctx=pd.read_csv(d/'context.csv').set_index('id')
value=pd.read_csv(d/'value.csv').set_index('id')
def select(text):
 mode='adaptive'
 for prefix,k in [('credited ','direct_order'),('probability ','bare'),('legacy ','overall')]:
  if text.startswith(prefix):mode=k;text=text[len(prefix):];break
 subset=r[r[mode].notna()].copy()
 subset['overall']=subset[mode]
 _,x=plan(subset,text)
 if x is None:raise ValueError('use one mechanism')
 return r[(r.id==x.id)&(r.metric==x.metric)].iloc[0]
def investigate(x):
 if not x.testable:raise ValueError('held support missing')
 prepare(db,x.season)
 e,g,ci=recount(db,x);k=x.metric
 direct=e[e[k]&e.direct.fillna(False).astype(bool)]
 if pd.notna(x.credits):assert len(direct[direct.fold<6])==x.credits
 # Look for negative instances. Match period and then the most frequent
 # additional teammate using lineup counts alone.
 a=q('select game_id,control,k,arm,period_no,five from arms').df()
 a=a.merge(e.groupby(['game_id','control'])[k].sum().rename('counted').reset_index(),how='left',on=['game_id','control']).fillna({'counted':0})
 other=a.five.explode().astype(int)
 pid=other[~other.isin([x.i,x.j])].value_counts().sort_index().idxmax()
 a['co']=a.five.map(lambda t:pid in t)
 def check(extra):
  obs=a.groupby(['game_id','k',extra,'arm']).counted.agg(['sum','size']).unstack().dropna()
  m=obs['size'].min(axis=1);w=m.groupby(level=0).sum()
  if len(w)<10 or w.sum()**2<8*(w**2).sum() or obs['size'].sum().min()<200:return np.nan
  return 100*((obs['sum'][1]/obs['size'][1]-obs['sum'][0]/obs['size'][0])*m).sum()/m.sum()
 period,co=check('period_no'),check('co')
 loo=100*((g.a1-g.a0).sum()-(g.a1-g.a0))/(g.m.sum()-g.m)
 c=ctx.loc[x.id];b=value.loc[x.id]
 dr=c['dr_'+k] if min(c.on_ess,c.off_ess)>=8 else np.nan
 h=g[g.fold>=6];con=(h.a1-h.a0)*np.sign(x.delta)
 result='reversed or zero' if x.delta*x.deltah<=0 else 'repeated above floor' if x.hit else 'below practical floor'
 challenge='direction changes' if any(y*x.deltaf<0 for y in [period,co,dr,loo.min(),loo.max()]) else 'no observed sign reversal in supported checks'
 def fmt(n):return f'{n:+.2f}' if pd.notna(n) else 'insufficient overlap'
 title=f'{x.srcname} → {x.dstname} · {x.season} · {registry[k][0]}'
 body=f"""# {title}

**{result.capitalize()}** · {x.comp} · {x.tier} · team {x.team}. Adaptive rank {x.adaptive:.0f}, BI20 rank {x.overall:.0f}.

With the source on court versus off, the recipient recorded {100*g.a1.sum()/g.m.sum():.2f} versus {100*g.a0.sum()/g.m.sum():.2f} per 100 matched offensive controls. Discovery {fmt(x.delta)}, held {fmt(x.deltah)}, combined {fmt(x.deltaf)}. The combined game bootstrap interval is [{fmt(ci[0])}, {fmt(ci[1])}] before selection adjustment. {len(g)} games, {g.m.sum():.0f} weighted controls per arm. Full-family q = {x.q:.3f}.

## What challenges the lead?

* The least supportive held game was {con.idxmin()}. Removing one game at a time gives {fmt(loo.min())} to {fmt(loo.max())}.
* Matching period gives {fmt(period)}. Matching presence of frequent teammate {pid} gives {fmt(co)}. Cross-fitted adjustment gives {fmt(dr)} under a different exposure mix. Overall, {challenge}.
* {len(direct)} recorded makes credit the source directly. This identifies a subset of assisted makes. It cannot establish screens, gravity or missed passes.
* Recipient attempts changed by {fmt(b.att)} per 100. Expected field points changed by {fmt(b.exppts)}, finishing relative to expectation by {fmt(b.finishing)}, and remaining scoring by {fmt(b.residual)}. Total recipient points changed by {fmt(b.pts)}. This is not team surplus.

Private retrospective lead. No causal or certified conclusion. [Games](games.csv) · [Attempts](attempts.csv)
"""
 return body,e,g,dict(title=title,id=x.id,metric=k,rank=x.adaptive,old=x.overall,held=x.deltah,combined=x.deltaf,credits=len(direct),period=period,co=co,dr=dr,lower=ci[0],upper=ci[1],status=result)
if __name__=='__main__':
 if len(sys.argv)>1:
  try:print(investigate(select(' '.join(sys.argv[1:])))[0].split('[Games]')[0])
  except ValueError as err:print('Abstain',err)
  sys.exit()
 rows=[];gallery=['# Private scouting notebook','Rates per 100 matched offensive controls. All findings are exploratory.']
 for _,x in r[(r.adaptive<=10)|(r.direct_order<=5)|(r.bare<=3)|r.overall.isin([5,110,169,8322])].sort_values('adaptive').iterrows():
  body,e,g,row=investigate(x)
  sub=d/f'case-{x.id}-{x.metric}';sub.mkdir(exist_ok=True)
  (sub/'report.md').write_text(body);e.to_csv(sub/'attempts.csv',index=False);g.to_csv(sub/'games.csv')
  gallery.append(f"- [{row['title']}]({sub.name}/report.md) · {row['status']} · held {x.deltah:+.2f}")
  rows.append(row)
 save(pd.DataFrame(rows),'recounts')
 (d/'notebook.md').write_text('\n\n'.join(gallery)+'\n')
 print('direct',[(n,r.nsmallest(n,'direct_order').hit.sum()) for n in [10,50,100,500]])
 for text in ['film 2026','gravity','top cuts 2015','top confirmed','top dunks 2027','publish']:
  try:select(text)
  except ValueError:continue
  raise AssertionError(text)
 assert select('Castle with Wembanyama dunks 2026').id==49781
 print('refusal and retrieval checks passed')
