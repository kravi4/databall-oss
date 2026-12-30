from base import *
import sys
sys.path.insert(0,'../bi20')
from analyst import plan,registry
x=pd.read_csv(parent/'investigations.csv',low_memory=False).merge(pd.read_csv(parent/'direct.csv'),how='left',on=['id','metric'])
def select(text):
 key='direct_order'
 for prefix,m in [('probability ','bare'),('adaptive ','adaptive'),('legacy ','overall')]:
  if text.startswith(prefix):text=text[len(prefix):];key=m;break
 z=x[x[key].notna()].copy();z['overall']=z[key]
 _,r=plan(z,text)
 if r is None:raise ValueError('specify one supported finish')
 return x[(x.id==r.id)&(x.metric==r.metric)].iloc[0]
def read(s):return pd.read_csv(d/(s+'.csv')).set_index('id')
team,geo,inf=map(read,['collective','composition','influence'])
other=pd.read_csv(d/'displacement.csv')
names=pd.read_csv(old/'names.csv')
def recount(rows):
 db.register('chosen',rows[['id','metric']])
 q(f"""create table witness as select e.id,c.metric,e.game_id,e.control,e.action_id,e.arm,e.w,e.k,e.hit,e.passer,e.passer=e.i as direct,
 s.period,s.sec,s.description,s.five,s.z,m.previous_action,m.gain,m.assist_share,m.decay_previous,b.pts team_points,b.closeout,fold,
 case c.metric {' '.join("when '"+k+"' then e."+k for k in metrics)} end flag
 from '{v}/events*.parquet' e join chosen c using(id) join '{v}/shots.parquet' s using(game_id,control,action_id)
 join '{d}/balance.parquet' b using(game_id,control) join folds using(game_id)
 left join '{d}/moves.parquet' m using(game_id,control,action_id)""")
def report(r,write):
 if not r.testable or r.metric not in metrics:raise ValueError('insufficient historical support')
 i=int(r.id);k=r.metric;t=team.loc[i];a=geo.loc[i];u=inf.loc[i]
 ev=q(f"from witness where id={i} and metric='{k}' order by game_id,control,action_id").df()
 assert not ev.duplicated(['game_id','action_id']).any()
 g=q(f"from '{d}/games.parquet' join folds using(game_id) where id={i} order by game_id").df()
 assert np.isclose(100*g.total.sum()/g.mass.sum(),t.total)
 assert np.isclose(t.src+t.rec+t.others+t.residual,t.total,atol=1e-6)
 e=ev[ev.flag==1].copy()
 e['signed']=e.w*(2*e.arm-1)
 for suffix,folds in [('',range(6)),('h',range(6,10)),('f',range(10))]:
  assert np.isclose(100*e[e.fold.isin(folds)].signed.sum()/g[g.fold.isin(folds)].mass.sum(),r['delta'+suffix],atol=1e-7)
 g['event_diff']=g.game_id.map(e.groupby('game_id').signed.sum()).fillna(0)
 g['team_rate']=100*g.total/g.mass
 h=g[g.fold>=6];evidence=h.loc[(h.event_diff*np.sign(r.delta)).idxmax()];opposition=h.loc[(h.event_diff*np.sign(r.delta)).idxmin()]
 p=other[other.id==i].merge(names[names.season==r.season],on='pid',how='left',validate='1:1').sort_values('rate')
 assert np.isclose(p.rate.sum(),t.others,atol=1e-6)
 def player(t):return f'{t.player if pd.notna(t.player) else int(t.pid)} ({t.rate:+.2f})'
 def band(v,se):return f'{v:+.2f} [{v-1.96*se:+.2f}, {v+1.96*se:+.2f}]'
 title=f'{r.srcname} → {r.dstname} · {r.season} · {registry[k][0]}'
 verdict='Practical repeat' if r.hit else 'Direction reversed or vanished' if r.deltah*r.delta<=0 else 'Below practical threshold'
 risk='Opponent composition can reverse the sign.' if u.total_min*u.total_max<=0 else 'The sign survives removing each opponent separately.'
 credit=int(e.direct.sum())
 body=f"""# {title}

**{verdict}.** Private {r.comp} / {r.tier} comparison across {len(g)} games and {g.mass.sum():.0f} matched controls per arm. Rates per 100. Brackets give approximate 95% game-cluster intervals before selection correction.

## Does the recorded finish repeat?

Discovery {r.delta:+.2f}, held {r.deltah:+.2f}, combined {r.deltaf:+.2f}. {credit} made finishes credit the source. The most supportive held contribution was {evidence.game_id} and the least supportive was {opposition.game_id}. Full-family q = {r.q:.3f}.

## Did the recipient get more opportunities or different ones?

Total attempts changed by {band(t.fga,t.fga_se)}, close twos by {band(u.close2,u.close2_se)} and threes by {band(u.outside,u.outside_se)}. Free throw attempts changed by {t.fta:+.2f}. Unplaced shares off and on were {a.missing0:.1%} and {a.missing1:.1%}.

Expected field points changed by {band(u.xg,u.xg_se)}. Finishing above expectation changed by {band(u.execution,u.execution_se)}. The score model uses recorded attempt type, which can reflect the play's outcome. No direct measurement of defensive attention.

## Where did the scoring go?

| Component | Change |
|---|---:|
| Source entering lineup | {t.src:+.2f} |
| Recipient | {band(t.rec,t.rec_se)} |
| Other players including outgoing replacements | {t.others:+.2f} |
| Unassigned | {t.residual:+.2f} |
| Team | {band(t.total,t.total_se)} |

Other-player extremes were {player(p.iloc[0])} and {player(p.iloc[-1])}. These combine changes in court time and scoring. The source is absent in the comparison arm, so their scoring line cannot measure marginal value alone.

Leaving out one opponent at a time produces team estimates from {u.total_min:+.2f} to {u.total_max:+.2f}. {risk} Rotation selection remains a competing explanation. No causal or tactical certification.
"""
 if write:
  path=d/f'case-{i}-{k}';path.mkdir(exist_ok=True)
  ev.to_csv(path/'attempts.csv',index=False);p.to_csv(path/'players.csv',index=False);g.to_csv(path/'games.csv',index=False)
  (path/'report.md').write_text(body+'\n[Attempt and chain evidence](attempts.csv) · [Games](games.csv) · [Other players](players.csv)\n')
  return f'- [{title}]({path.name}/report.md) · {verdict} · team {t.total:+.2f}'
 return body
if __name__=='__main__':
 if len(sys.argv)>1:
  try:
   r=select(' '.join(sys.argv[1:]));recount(r.to_frame().T.astype({'id':int}));print(report(r,False))
  except ValueError as err:print('Abstain',err)
 else:
  cases=pd.read_csv(parent/'recounts.csv')[['id','metric']]
  rows=pd.concat([x.nsmallest(5,'direct_order'),x.merge(cases,on=['id','metric'])]).drop_duplicates(['id','metric'])
  recount(rows)
  notes=[report(r,True) for _,r in rows.iterrows()]
  (d/'notebook.md').write_text('# Private BI22 scouting reports\n\nPer 100 matched offensive controls. Each report includes lineup, game and shot evidence.\n\n'+'\n\n'.join(notes)+'\n')
  for bad in ['Boston film','top gravity','confirmed top dunk','2027 top lob','top cuts 2015','deploy']:
   try:select(bad)
   except ValueError:continue
   raise AssertionError(bad)
  assert select('Castle with Wembanyama dunks 2026').id==49781
  print(len(notes),'reports, event recounts, six refusals and Castle lookup passed')
