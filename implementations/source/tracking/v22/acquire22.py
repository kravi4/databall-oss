"""Local-only resumable NBA optical sampling. No media download."""
import csv,hashlib,subprocess,zipfile,gzip,os,time,orjson as js,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
root=Path(os.environ.get('DATABALL_ROOT',Path.home()/'databall'))
def sha(x):return hashlib.sha256(('22:'+x).encode()).hexdigest()
def split():
 rows=[r for r in csv.DictReader(open('results/inventory.csv')) if r['quality']!='empty']
 assert len(set(r['game'] for r in rows))==len(rows)==1298
 for r in rows:r['split']=r['role'] if r['role']!='unpaired' else 'reserve'
 for src in ['SportVU','Game Pulse']:
  pool=sorted([r for r in rows if r['source']==src and r['game'].startswith('002') and r['role']=='unpaired'],key=lambda r:sha(r['game']))
  for i,r in enumerate(pool[:128]):r['split']='train' if i<96 else 'cal' if i<112 else 'test'
 with open('optical/split.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 return [r['game'] for r in rows if r['split'] in ['train','cal','test']]
def frames(g):
 if g.startswith('00215'):
  m=next(x for x in csv.DictReader(open(root/'catalog/data/sportvu.csv')) if x['game_id']==g)
  p=root/'var/statrapm/raw'/m['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256']
  obj=js.loads(subprocess.check_output(['bsdtar','-xOf',str(p)]));assert str(obj['gameid']).zfill(10)==g
  prev=-1
  for e in obj['events']:
   for q,t,c,_,__,ps in e['moments']:
    if t is None or t<prev+170 or c is None:continue
    prev=t
    yield q,t,c,{int(a[1]):(int(a[0]),*a[2:4]) for a in ps if a[1]!=-1},next((a[2:5] for a in ps if a[1]==-1),None)
 else:
  with zipfile.ZipFile(next((root/'var/gamepulse').glob('*.zip'))) as z:
   with gzip.open(z.open(next(n for n in z.namelist() if n.endswith('/'+g+'/tracking.jsonl.gz')))) as f:
    for b in f:
     r=js.loads(b)
     if r['phase']!='period' or r['game_clock_ms'] is None:continue
     assert r['game_id']==g and r['units']=='feet'
     people={}
     for p in r['home_players']+r['away_players']:
      if p['on_court'] and p['xyz'] and None not in p['xyz'][:2]:
       x,y=p['xyz'][:2];people[p['player_id']]=(p['team_id'],47+x,25+y)
     ball=(r.get('ball') or {}).get('xyz')
     yield r['period'],r['timestamp_ms'],r['game_clock_ms']/1000,people,([ball[0]+47,ball[1]+25,ball[2]] if ball and None not in ball else None)
def collect(g):
 start=time.time();path=Path('optical/'+g+'.npz')
 if path.exists():
  with np.load(path) as d:return g,len(d['xy']),'resumed'
 try:
  spans=[];cur=[];last=None;total=0
  for q,t,c,p,b in frames(g):
   total+=1
   if not last or q!=last[0] or not(100<=t-last[1]<=300 and .08<=last[2]-c<=.32):
    if len(cur)>=9:spans.append(cur)
    cur=[]
   last=(q,t,c);cur.append((q,t,c,p,b))
  if len(cur)>=9:spans.append(cur)
  candidates=[]
  for j,s in enumerate(spans):
   for i in range(0,len(s)-8,6):
    if len(s[i][3])==10:candidates.append((j,i))
  rng=np.random.default_rng(int(sha(g)[:8],16));rng.shuffle(candidates)
  xy=[];ids=[];timecode=[];balls=[]
  for j,i in candidates:
   s=spans[j][i:i+56];p=s[0][3];ns=sorted(p,key=lambda n:(p[n][0],n))
   if p[ns[0]][0]!=p[ns[4]][0] or p[ns[5]][0]!=p[ns[9]][0] or p[ns[0]][0]==p[ns[9]][0]:continue
   a=np.full((56,10,2),np.nan,'f');clock=np.full((56,3),np.nan);ball=np.full((56,3),np.nan,'f')
   for k,(q,t,c,pl,b) in enumerate(s):
    clock[k]=[q,t,c]
    if b and len(b)==3:ball[k]=b
    for l,n in enumerate(ns):
     if n in pl and pl[n][0]==p[n][0]:a[k,l]=pl[n][1:]
   if not np.isfinite(a[:8]).all((0,2)).any():continue
   xy.append(a);ids.append(ns);timecode.append(clock);balls.append(ball)
   if len(xy)>=48:break
  if not xy:raise ValueError('no eligible segments')
  tmp=path.with_suffix('.part.npz')
  np.savez_compressed(tmp,xy=xy,ids=ids,time=timecode,ball=balls,frames=total)
  tmp.replace(path);return g,len(xy),round(time.time()-start,2)
 except Exception as e:return g,0,repr(e)[:150]
if __name__=='__main__':
 games=split()
 with ProcessPoolExecutor(3) as pool:
  for result in pool.map(collect,sorted(games,key=sha)):print(*result,flush=True)
