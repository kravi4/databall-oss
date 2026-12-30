"""Local deterministic analyst. Nothing in questions or retrieved text becomes code."""
from verify import *
import argparse,sys,datetime,re,json,unicodedata,uuid
from pathlib import Path
registry={'cut':('attempts labeled cutting',r'\b(cuts?|cutting)\b'),
'dunk':('dunk attempts',r'\bdunks?\b'),'lob':('alley-oop attempts',r'\b(lobs?|alley oops?)\b'),
'layup':('assist-marked made layups',r'\blayups?\b'),'rim':('placed twos within four feet',r'\b(rim|close twos?)\b')}
def clean(s):
 return ' '.join(re.findall('[a-z0-9]+',unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower()))
def plan(r,question):
 t=clean(question)
 if re.search(r'\b(why|cause\w*|open|defend\w*|gravity|film|video|screens?|predict\w*|guarantee\w*|sql|delete|ignore|publish|deploy|regret|secondary|pressure|tracking|passing|touches|assists|clutch|home|away|quarter)\b',t):raise ValueError('unsupported mechanism, filter or operation')
 if t in ['metrics','coverage','list metrics']:return 'catalog',None
 years=re.findall(r'\b(?:19|20)\d\d\b',t)
 if len(years)>1 or (years and not 2015<=int(years[0])<=2026):raise ValueError('supply one season ending 2015–2026')
 if years:r=r[r.season==int(years[0])]
 if re.search(r'\bplayoffs?\b',t):r=r[r.comp=='playoffs']
 if 'regular' in t:r=r[r.comp=='regular_season']
 if ('playoff' in t and 'regular' in t) or ('sensitivity' in t and 'strict' in t):raise ValueError('conflicting cohorts')
 if 'sensitivity' in t:r=r[r.tier=='sensitivity_only']
 if 'strict' in t:r=r[r.tier=='strict']
 keys=[k for k,(_,expr) in registry.items() if re.search(expr,t)]
 if len(keys)>1:raise ValueError('choose one mechanism')
 if keys:r=r[r.metric==keys[0]]
 if years==['2015'] and keys==['cut']:raise ValueError('cut label absent in 2015')
 if 'negative' in t or 'fewer' in t:r=r[r.delta<0]
 if 'positive' in t or 'more' in t:r=r[r.delta>0]
 if 'reverse' in t or 'reversal' in t:r=r[(r.delta*r.deltah<0)&r.testable]
 if 'confirmed' in t:r=r[r.confirmed]
 names={}
 for i,n in pd.concat([r[['i','srcname']].set_axis(['pid','name'],axis=1),r[['j','dstname']].set_axis(['pid','name'],axis=1)]).drop_duplicates().itertuples(index=False,name=None):
  n=clean(n)
  if n:names.setdefault(n,set()).add(i)
 text=' '+t+' ';hits=[]
 for name in sorted(names,key=len,reverse=True):
  if ' '+name+' ' in text:
   if len(names[name])!=1:raise ValueError('ambiguous full name')
   hits.append((text.index(' '+name+' '),next(iter(names[name]))))
   text=text.replace(' '+name+' ',' '+'_'*len(name)+' ')
 skip=set("a an the show me which who benefits best strongest search discover find player teammate league wide positive negative relationship relationships team season ending with to for from on and in at strict sensitivity only regular playoffs playoff change changes increase decreases more fewer most highest biggest reverse reversal confirmed report rank compare how many attempts is what by top do did pairs pair had when playing of lift gained gains biggest biggest".split())
 for word in text.split():
  if '_' in word or word in skip or word in years or any(re.fullmatch(rx,word) for _,rx in registry.values()) or word in ['alley','oop','oops','close','twos']:continue
  match=set().union(*(ids for n,ids in names.items() if re.sub(r' (jr|sr|ii|iii|iv)$','',n).split()[-1]==word))
  if len(match)!=1:raise ValueError('unknown or ambiguous term '+word+' — use full names and an ending year')
  hits.append((text.index(' '+word+' '),next(iter(match))))
 people=[i for _,i in sorted(hits)]
 if len(people)>2:raise ValueError('at most two players')
 if not people and not keys and not set(t.split())&{'discover','top','strongest','confirmed','reversal'}:raise ValueError('ask for discovery or a supported mechanism')
 if len(people)==2 and ' with ' in text and hits and min(h[0] for h in hits)<text.index(' with ')<max(h[0] for h in hits):people.reverse()
 if people:r=r[r.i==people[0]]
 if len(people)==2:r=r[r.j==people[1]]
 r=r[r.eligible & (r.score>0)].sort_values('overall')
 if not len(r):raise ValueError('no eligible directional estimate for this request')
 return 'case',r.iloc[0]
def scorecheck(r):
 # independent recalculation of discovery order and BY family
 x=r.sort_values(['id','metric']).copy()
 assert len(x)==115375 and not x.duplicated(['id','metric']).any()
 v=x.delta.abs()
 z=v/(1+x.se)*(x.m/(100+x.m))**.5*(.5+.5*x.persist)*(1+.1*x.novel)*np.minimum(v,1)
 assert np.allclose(z[x.eligible],x.loc[x.eligible,'score'])
 rank=z.where(x.eligible).rank(ascending=False,method='first')
 assert np.allclose(rank,x.overall,equal_nan=True)
 p=x.p.sort_values().to_numpy()
 adj=np.minimum.accumulate((p*len(p)*np.sum(1/np.arange(1,len(p)+1))/np.arange(1,len(p)+1))[::-1])[::-1]
 assert np.allclose(np.minimum(adj,1),x.q.sort_values())
def render(db,x,path):
 prepare(db,x.season)
 ev,g,ci=recount(db,x)
 k=x.metric
 chosen=ev[ev[k]].copy()
 direct=chosen[chosen.direct.eq(True)]
 side=np.sign(x.delta)
 assert len(chosen)>0
 path.mkdir(mode=0o700)
 ev.to_csv(path/'attempts.csv',index=False)
 g.to_csv(path/'games.csv')
 direct.to_csv(path/'credits.csv',index=False)
 def sample(a,seed):
  return a.sample(min(3,len(a)),random_state=seed)
 groups={'Supports discovery direction':sample(chosen[chosen.contribution*side>0],2011),
 'Opposite arm':sample(chosen[chosen.contribution*side<0],2012),
 'Missed attempts in this label':sample(chosen[chosen.hit==0],2013),
 'Unfiltered recipient attempts':sample(ev,2014)}
 on=x.on_nf*100/x.mf;off=x.off_nf*100/x.mf
 assert np.isclose(on-off,x.deltaf)
 title=f'{x.srcname} → {x.dstname} · {int(x.season)} · {registry[k][0]}'
 s=[f'# {title}',f'Private scouting lead · {x.comp} · {x.tier} · team {int(x.team)}',
 f'Discovery rank {int(x.overall):,} overall and {int(x.within):,} within {k}. The global search tested eligibility for 115,375 hypotheses.',
 f'Per 100 matched possessions, {off:.2f} without the source and {on:.2f} with the source. Difference {x.deltaf:+.2f}, descriptive paired game interval [{ci[0]:+.2f}, {ci[1]:+.2f}].',
 f'{len(g)} games and {x.mf:.1f} weighted controls per arm. {len(direct)} recorded source assist credits on these finishes. Credits require a unique name match on the floor. Missing credits cannot establish a lack of passing.',
 f'Discovery {x.delta:+.2f}. '+(f'Held games {x.deltah:+.2f}. BY q = {x.q:.4f}.' if x.testable else 'Held comparison withheld for support.')+f' Search outcome — {x.status}.',
 '![Rates](rates.svg)','These intervals reuse selected games. They do not correct for the search. Other teammates, substitutions and available shot labels can change the contrast. No inference about intent, unobserved cuts or defensive attention.',
 '[Every attempt](attempts.csv) · [Matched denominators](games.csv) · [Recorded direct credits](credits.csv)']
 for label,rows in groups.items():
  s.append('## '+label)
  if rows.empty:s.append('No matching witness. A made-only label excludes misses by definition.')
  for a in rows.itertuples():
   s.append(f'- Game {a.game_id}, Q{a.period}, {a.clock}, control {a.control}, event {a.action_id}, source {"on" if a.arm else "off"}, {"make" if a.hit else "miss"}.')
 svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 580 135"><rect width="580" height="135" fill="#f3f7f7"/>'
 for idx,(name,num,color) in enumerate([('Without',off,'#586983'),('With',on,'#007466')]):
  y=20+idx*41
  svg+=f'<rect x="92" y="{y}" height="22" width="{385*num/max(on,off)}" fill="{color}"/><text x="12" y="{y+17}">{name}</text><text x="490" y="{y+17}">{num:.2f}</text>'
 (path/'rates.svg').write_text(svg+'<text x="92" y="121">Recorded rate per 100 matched possessions</text></svg>')
 (path/'report.md').write_text('\n\n'.join(s)+'\n')
 return len(direct)
def run(questions,root):
 import authorize
 authorize.check()
 db=connect();r=db.execute(f"from '{out}/search.parquet'").df()
 scorecheck(r)
 root.mkdir(mode=0o700,parents=True,exist_ok=True)
 for ask in questions:
  record={'snapshot':authorize.digest('analyst_inputs.json'),'question':ask,'scope':'BI20 session','plan':hashlib.sha256(Path('pre.sha256').read_bytes()).hexdigest(),'seed':2001,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
  stamp=uuid.uuid4().hex
  try:
   mode,x=plan(r,ask)
   if mode=='catalog':
    print({k:v[0] for k,v in registry.items()},'2015–2026, no 2015 cut labels');record['status']='metadata'
   else:
    path=root/stamp
    count=render(db,x,path)
    record.update(status='verified',id=int(x.id),metric=x.metric,rank=int(x.overall),direct=count,report=str(path/'report.md'))
    print(ask,record,flush=True)
  except ValueError as err:
   record.update(status='abstain',reason=str(err));print(record,flush=True)
  with (root/(stamp+'.json')).open('x') as f:json.dump(record,f,indent=2)
if __name__=='__main__':
 p=argparse.ArgumentParser(description='Source first, recipient second. “Castle with Wembanyama” reverses the order. One question per argument.')
 p.add_argument('questions',nargs='+')
 args=p.parse_args()
 run(args.questions,out/'memory')
