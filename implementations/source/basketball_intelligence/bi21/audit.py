from base import *
x=pd.read_csv(d/'investigations.csv',low_memory=False)
assert len(x)==115375 and not x.duplicated(['id','metric']).any()
assert x.season.nunique()==12 and not x.confirmed.any()
assert not x.query("season==2015 and metric=='cut'").nb.notna().any()
assert x[x.adaptive<=50].hit.sum()==23
z=x.merge(pd.read_csv(d/'direct.csv'),on=['id','metric'],validate='1:1')
assert z.credits.ge(z.games).all()
save(pd.DataFrame([[k,len(g),g.hit.sum(),g.flip.sum(),g.metric.nunique()] for k in [10,50,100,500] for g in [z.nsmallest(k,'direct_order')]],columns='k n hits flips channels'.split()),'posthoc')
b=pd.read_csv('../boston/v1/claims.csv')
assert not b.certified.any() and not b.historical_admission.any()
save(b.groupby(['kind','certified','historical_admission']).size().reset_index(name='records'),'boston_scope')
c=pd.read_csv(d/'context.csv');w=pd.read_csv(d/'value.csv')
assert len(c)==len(w)==23075 and c.id.is_unique and w.id.is_unique
print('clipped',sum(c['clip']>0),'ESS insufficient',sum(c[['on_ess','off_ess']].min(axis=1)<8),'unsupported scoring',sum(w.unsupported>0))
rows=[]
for k in metrics:
 g=x[x.metric==k].merge(c,on='id').dropna(subset=['dr_'+k])
 for y,t in [('all',g),*g.groupby('season')]:
  a=t[(t.on_ess>=8)&(t.off_ess>=8)]
  for field in ['dr_'+k,'std_'+k,'reg_'+k,'nb']:
   e=a[field]-a.deltaf
   rows.append([k,y,field,len(a),e.abs().median(),(a[field]*a.deltaf<0).mean(),(a[field]*a.deltaf<=-1).sum()])
save(pd.DataFrame(rows,columns='metric year method n median_abs_change sign_change opposed_product'.split()),'adjustment')
# Conditional on the selected lists. Reweight held games in common.
sub=x[(x.adaptive<=50)|(x.overall<=50)|(x.bare<=50)].reset_index(drop=True)
db.register('sub',sub)
g=q(f"""select id,game_id,mass,metric,case metric {' '.join("when '"+k+"' then "+k+"1-"+k+"0" for k in metrics)} end diff from '{v}/game*.parquet' join sub using(id) where fold>=6 order by id,game_id,metric""").df()
g=g.merge(sub[['id','metric']].reset_index(),on=['id','metric'])
idx=g['index'].to_numpy();game=pd.factorize(g.game_id)[0];rng=np.random.default_rng(2121)
rows=[]
for _ in range(2000):
 w=rng.exponential(size=game.max()+1)[game]
 gain=np.bincount(idx,w*g['diff'],minlength=len(sub))*100
 mass=np.bincount(idx,w*g.mass,minlength=len(sub))
 good=(np.sign(sub.delta)*gain>=mass)&(mass>0)&sub.testable
 rows.append([good[sub[method]<=50].mean() for method in ['overall','adaptive','bare']])
boot=pd.DataFrame(rows,columns=['parent','adaptive','bare'])
print((boot.sub(boot.parent,axis=0)).quantile([.025,.975]))
save(boot,'game_bootstrap')
print('support',x.groupby('tier').size(),x.groupby('comp').size())
print('conditional false sign',x[x.adaptive<=50].lfsr.mean())
