"""All data here are evaluation only. Holds signs at independent game level."""
from verify20 import rows
from evaluate import m
from sensors import *
import itertools
from scipy.spatial import ConvexHull
from scipy.stats import norm
def comparison():
 games=defaultdict(Counter)
 for r in rows('clips'):
  for k in ['hits','eligible','issued','success','spans','started']:games[r['clip'][:10],r['model']][k]+=int(r[k])
 dump('games',[dict(game=g,model=k,**v) for (g,k),v in games.items()])
 tests=[]
 for k in sorted({b for g,b in games}):
  pairs=[(v,games[g,'fusion']) for (g,b),v in games.items() if b==k and v['spans']]
  d=np.array([a['success']-b['success'] for a,b in pairs])
  signs=np.array(list(itertools.product([-1,1],repeat=len(d))))
  tests.append(dict(model=k,delta=int(d.sum()),p=np.mean(abs(signs@d)>=abs(d.sum())),holm='',clusters=len(d)))
 family=sorted([r for r in tests if set(r['model'])<=set('ABCDE') or r['model']=='v27'],key=lambda r:r['p'])
 assert len(family)==31
 prev=0
 for i,r in enumerate(family):
  r['holm']=prev=max(prev,min(1,(31-i)*r['p']))
 dump('contrasts',tests)
 z=[(a['success']/a['spans']-games[g,'fusion']['success']/a['spans']) for (g,k),a in games.items() if k=='v27' and a['spans']]
 sd=np.std(z,ddof=1)
 dump('power',[dict(assumed_sd=s,observed_sd=sd,target=.05,games=max(6,math.ceil(((norm.ppf(.975)+norm.ppf(.8))*s/.05)**2))) for s in [.05,.1,.15,.2]])
def quality():
 d=read('fixture');pri=read('priors');observed=[];audit=[];manual=[];timing=[];tactics=[];seed=[];events=[];gaps=[]
 for u,c in sorted(d['data'].items()):
  v=json.load(gzip.open('runs/'+u+'.gz'))[0];y=c['labels'];tr=m(v['v27']);p=pri[u];a=json.load(gzip.open('measurements/'+u+'.gz'))
  cam=np.load('measurements/'+u+'.npy');b=np.load('measurements/'+u+'.npz');ix=b['ix'];feet=b['px']
  for r in csv.DictReader(open('inputs/manual.csv')):
   if u!=r['clip']:continue
   i=int(r['index']);H=p[i]['H'];land=r['landmark'];scale=np.array([640/856,360/480] if u.startswith('00225') else [1,1])
   xy=transform(H,np.array([float(r['x']),float(r['y'])])*scale)
   pt=[47,25] if land=='center' else [19 if land.startswith('left') else 75,17 if land.endswith('far') else 33]
   row=dict(clip=u,i=i,prior=math.dist(xy,pt),corrected=math.dist(xy+np.array(v['v27'][i]['camera']),pt),box='',contact='')
   if r['foot_x']:
    gt=np.array([float(r['foot_x']),float(r['foot_y'])])*scale
    sel=np.where(ix[:,0]==i)[0]
    if len(sel):
     j=sel[np.linalg.norm(ix[sel,6:8]-gt,axis=1).argmin()]
     row.update(box=math.dist(gt,ix[j,6:8]),contact=math.dist(gt,feet[j]))
   manual.append(row)
  for r in csv.DictReader(open('baseline/landmarks.csv')):
   if r['clip']!=u:continue
   ref=100*(int(r['ref_left'])+int(r['ref_right']))+100-400
   choices=[e[1] for e in a['events'] if e[0]==r['event']]
   # Record any nearest-match association as reference-assisted only.
   events.append(dict(clip=u,event=r['event'],n=len(choices),unique_error_ms=choices[0]-ref if len(choices)==1 else '',nearest_oracle=min([abs(t-ref) for t in choices],default='')))
  for s in [s for s in d['spans'] if s['clip']==u and s['hz']==5]:
   # Supply true state once, then update online with same-name measurements. No later truth in update.
   for n in s['ids']:
    for init in [False,True]:
     pos=None;vel=np.zeros(2);hits=0;alive=True;run=0;token=None
     for h,j in enumerate(s['indices']):
      y0=np.array(y[j]['true'][n]);q=tr[j-2].get(n) if j>=2 else None
      if h==0 and init:pos=y0.copy()
      elif pos is None:pos=np.array(q[1]) if q else None
      else:
       pred=pos+.2*vel;pos=pred
       if q and math.dist(pred,q[1])<9:
        res=np.array(q[1])-pred;pos=pred+.8*res;vel+=1.4*res
      if q and token is None:token=q[0]
      if q and token!=q[0]:alive=False
      if j>=2 and pos is not None and math.dist(pos,y0)<=5:hits+=1
      else:alive=False
      if alive:run+=1
     seed.append(dict(clip=u,poss=s['id'],player=n,init=int(init),hits=hits,held=int(alive),run=run))
  for i,l in enumerate(y):
   if i<2 or not l:continue
   j=i-2;truth=l['true'];pred=tr[j];seq=v['v27'][j]
   for n,loc in truth.items():
    if n not in pred:continue
    dist=math.dist(loc,pred[n][1]);pr,proposal,prob=seq['risk'][n]
    prev=tr[j-1].get(n) if j>0 else None
    speed=math.dist(pred[n][1],prev[1])*5 if prev and prev[0]==pred[n][0] else -1
    observed.append([u,i,n,dist,pr,proposal,prob,speed,seq['source'][n]])
    if seq['source'][n]=='bridge':gaps.append(dict(clip=u,i=i,n=n,prob=prob,error=dist))
   if len(truth)!=10 or set(truth)!=set(pred):continue
   names=sorted(truth)
   if len([n for n in names if n.startswith('H')])!=5:continue
   def features(x):
    dst=cdist(x[:5],x[5:]);xx,yy=x.T
    area=ConvexHull(x[:5]).volume if np.linalg.matrix_rank(x[:5]-x[0])==2 else 0.
    return dst.min(1),dst.argmin(1),area,int((((xx<19)|(xx>75))&(yy>17)&(yy<33)).sum())
   t=features(np.array([truth[n] for n in names]));q=features(np.array([pred[n][1] for n in names]))
   tactics.append(dict(clip=u,i=i,nearest=np.abs(t[0]-q[0]).mean(),assignment=np.mean(t[1]!=q[1]),spacing=abs(t[2]-q[2]),paint=abs(t[3]-q[3]),within4=np.mean((q[0]<4)!=(t[0]<4))))
 dump('manual',manual);dump('events',events);dump('initialized',seed)
 if gaps:dump('filled',gaps)
 if tactics:dump('tactics',tactics)
 # Leave out the entire series or game. Calibrate descriptive reliability on other domains.
 def group(u):return u[:5] if u.startswith('004') else u[:10]
 def label(s):return (s[-1],int(s[7]//5) if 0<=s[7]<20 else (4 if s[7]>=20 else -1),int((s[5] or 0)>.35))
 tab=[];aggregate=[]
 for g in sorted(set(group(s[0]) for s in observed)):
  bins=defaultdict(list);pool=[]
  for r in observed:
   if group(r[0])!=g:bins[label(r)].append(r[3]);pool.append(r[3])
  ps={}
  for r in observed:
   if group(r[0])!=g:continue
   k=label(r)
   if k not in ps:
    errs=np.array(bins[k] if len(bins[k])>=30 else pool);ps[k]=((1+sum(errs<=5))/(2+len(errs)),np.quantile(errs,.9))
   prob,rad=ps[k];u,i,n,err,_,_,_,speed,source=r
   tab.append(dict(clip=u,i=i,n=n,source=source,speed_bin=k[1],error=err,prob=prob,r90=rad,hit=int(err<=5)))
 dump('observations',tab)
 for cut in [0,.3,.4,.5,.6,.7,.8,.9,.95]:
  t=[r for r in tab if r['prob']>=cut]
  if not t:continue
  pr=np.array([a['prob'] for a in t]);h=np.array([a['hit'] for a in t]);e=np.array([a['error'] for a in t]);rad=np.array([a['r90'] for a in t])
  aggregate.append(dict(cut=cut,n=len(t),correct=h.sum(),precision=h.mean(),coverage=len(t)/len(tab),brier=np.mean((h-pr)**2),nll=-np.mean(h*np.log(pr)+(1-h)*np.log1p(-pr)),radius=rad.mean(),coverage90=np.mean(e<=rad),utility4=h.sum()-4*(len(h)-h.sum())))
 dump('reliability',aggregate)
if __name__=='__main__':comparison();quality()
