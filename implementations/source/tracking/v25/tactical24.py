from links import *
import orjson
def main():
 rng=np.random.default_rng(23);tracks=[];pert=[];rows=[];events=[];missing=[];files=[]
 for p in sorted(Path('../Databall-ACB-v22').glob('*dynamic_events.json')):
  g=p.name.split('_')[0];a=orjson.loads(p.read_bytes());s=p.with_name(g+'_tracking_data.jsonl.gz')
  if not s.exists():continue
  for q in (p,s):files.append(dict(file=q.name,sha=hashlib.sha256(q.read_bytes()).hexdigest()))
  picks=defaultdict(list);miss=Counter();gaps=Counter();last=-1
  for k in a['picks']:picks[k['frame']].append(k)
  used=0;nf=0
  with gzip.open(s) as f:
   for line in f:
    r=orjson.loads(line);idx=r['frameIdx'];nf+=1
    if idx!=last+1 or r.get('gameClockStopped'):miss.clear()
    last=idx
    teams=[r.get(k) or [] for k in ['homePlayers','awayPlayers']]
    if not r.get('gameClockStopped'):
     for z in teams[0]+teams[1]:
      k=z.get('playerId')
      if not k:continue
      if z.get('isDetected'):
       if miss[k]:gaps[miss[k]]+=1
       miss[k]=0
      else:miss[k]+=1
    for event in picks.get(idx,[]):
     if event['period']!=r['period']:continue
     h=event['ballhandlerId'];ref=event['ballhandlerDefId']
     loc=[{z['playerId']:z['xyz'][:2] for z in t if z.get('playerId') and z.get('xyz') and None not in z['xyz'][:2]} for t in teams]
     if h in loc[1]:loc.reverse()
     x,y=loc
     if len(x)!=5 or len(y)!=5 or h not in x or ref not in y:continue
     d=cdist(list(x.values()),list(y.values()));_,m=linear_sum_assignment(d);j=list(x).index(h)
     tracks.append((g,list(x.values()),list(y.values()),j,list(y).index(ref)))
     events.append(dict(game=g,frame=idx,handler=h,defender=ref,coverage=event.get('scrDefType'),nearest=int(list(y)[d[j].argmin()]==ref),joint=int(list(y)[m[j]]==ref),clock_delta=abs(event['gameClock']-r['gameClock'])))
     for sigma in [0,1,2,5,10]:
      xx=np.array(list(x.values()));yy=np.array(list(y.values()))
      D=cdist(xx+rng.normal(0,sigma,xx.shape),yy+rng.normal(0,sigma,yy.shape));_,a1=linear_sum_assignment(D)
      pert.append((sigma,int(list(y)[D[j].argmin()]==ref),int(list(y)[a1[j]]==ref)))
     used+=1
  rows.append(dict(game=g,frames=nf,matched=used,**{k:len(a[k]) for k in ['picks','possessions','matchups','passes','off_ball_screens','handoffs','closeouts']}))
  missing.extend(dict(game=g,frames=l,count=n) for l,n in gaps.items())
  print(g,used,flush=True)
 dump('perturb',[dict(sigma=k,n=len(pert)//5,nearest=sum(n for l,n,j in pert if l==k),joint=sum(j for l,n,j in pert if l==k)) for k in [0,1,2,5,10]])
 assert sum(r['nearest'] for r in events)==1430 and sum(r['joint'] for r in events)==1422
 json.dump(tracks,open('audit/screens.json','w'))
 dump('acb_games',rows);dump('acb_events',events);dump('acb_gaps',missing);dump('acb_files',files)
 dump('acb_summary',[dict(games=len(rows),**{k:sum(r[k] for r in rows) for k in list(rows[0])[1:]},nearest=sum(r['nearest'] for r in events),joint=sum(r['joint'] for r in events),gap_runs=sum(r['count'] for r in missing))])
if __name__=='__main__':main()
