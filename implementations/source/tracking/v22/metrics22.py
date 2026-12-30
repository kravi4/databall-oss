from features21 import *
from evaluate import m
from oracles22 import scores
from scipy.spatial import ConvexHull
from verify20 import rows
import pyarrow as pa,pyarrow.parquet as pq
def geo(x):
 d=cdist(x[:5],x[5:]);joint=cdist(x,x)
 mask=np.triu_indices(10,1)
 return d.argmin(1),d.min(1),joint[mask],ConvexHull(x[:5]).volume if np.linalg.matrix_rank(x[:5]-x[0])==2 else 0,int(( ((x[:,0]<19)|(x[:,0]>75)) & (x[:,1]>17)&(x[:,1]<33)).sum())
def main():
 d=read('fixture');seq=sequences();res=[];detail=[];summ=[];players=[];table=[];ball=[];swap=[];counts=defaultdict(Counter)
 for u,c in sorted(d['data'].items()):
  labels=c['labels'];spans=[s for s in d['spans'] if s['clip']==u and s['hz']==5]
  v=json.load(gzip.open('runs/'+u+'.gz'))[0]
  v.update(json.load(gzip.open('frozen/follow/'+u+'.gz')));v['v17']=seq[u]
  for tag in ['BCKF','BCRTS','v21KF','v21RTS','v22']:
   pred=m(v[tag]);lag=0 if tag=='v22' else -2
   held,hits,*_=scores(pred,labels,spans,lag,0)
   issued=sum(len(pred[i+lag]) for i,l in enumerate(labels) if l and i+lag>=0)
   res.append(dict(clip=u,model=tag if lag else 'v22_same_index',held=held,hits=hits,issued=issued))
  models=['v17','v20','v21','BCF','CEG','CDEG','v22','BCRTS'];pr={t:m(v[t]) for t in models}
  for l in labels[:2]:
   if l:
    if l.get("ball"):ball.append(np.inf)
    for n in l["true"]:
     cc=counts[u,n];cc["total"]+=1;cc["issued"]+=0;cc["hits"]+=0
  for j,r in enumerate(v['v22']):
   for n,k,x,y in r['p']:
    prev=pr['v22'][j-1].get(n) if j else None
    vel=(np.array([x,y])-prev[1])*5 if prev and prev[0]==k else [None,None]
    table.append(dict(clip=u,game=u[:10],frame=j,video_s=int(u[11:])+j/5+.1,pts_shift_s=r['phase'],identity=n,track=k,x_ft=x,y_ft=y,vx=vel[0],vy=vel[1],confidence_proxy=r['risk'][n][2],visibility=r['visibility'][n],source=r['source'][n],revision='v22'))
   if j>=98 or not labels[j+2]:continue
   l=labels[j+2];truth=l['true']
   for n,y in truth.items():
    err={k:math.dist(y,z[j][n][1]) if n in z[j] else None for k,z in pr.items()}
    cc=counts[u,n];cc['total']+=1;cc['issued']+=err['v22'] is not None;cc['hits']+=err['v22'] is not None and err['v22']<=5
    if None not in err.values():
     detail.append([*err.values()])
     if r['source'][n]=='swap':swap.append([err['CDEG'],err['v22']])
   if l.get('ball'):
    b=r['b'];ball.append(math.dist(l['ball'][:2],b[:2]) if b else np.inf)
   names=sorted(truth)
   if len(names)!=10 or sum(n[0]=='A' for n in names)!=5 or any(set(p[j])!=set(names) for p in pr.values()):continue
   X=np.array([truth[n] for n in names]);a=geo(X)
   for tag,p in pr.items():
    Y=np.array([p[j][n][1] for n in names]);b=geo(Y)
    summ.append(dict(clip=u,model=tag,assignment=np.mean(a[0]!=b[0]),distance=np.mean(abs(a[1]-b[1])),pair=np.mean(abs(a[2]-b[2])),spacing=abs(a[3]-b[3]),paint=abs(a[4]-b[4]),within4=np.mean((a[1]<4)!=(b[1]<4))))
 pq.write_table(pa.Table.from_pylist(table),'results/tracks.parquet',compression='zstd')
 dump('player',[dict(clip=u,player=n,**a) for (u,n),a in sorted(counts.items())])
 dump('follow_clips',res)
 dump('follow',[dict(model=k,**{a:sum(r[a] for r in res if r['model']==k) for a in ['held','hits','issued']}) for k in sorted(set(r['model'] for r in res))])
 common=[];err=np.array(detail)
 for k,x in zip(models,err.T):
  rmse=np.mean(x*x)**.5;base=np.mean(err[:,0]**2)**.5
  rows_k=[r for r in summ if r['model']==k]
  common.append(dict(model=k,n=len(x),rmse=rmse,delta=rmse-base,gain=1-rmse/base,p90=np.quantile(x,.9),frames=len(rows_k),**{a:np.mean([r[a] for r in rows_k]) for a in list(summ[0])[2:]}))
 dump('common',common)
 z=np.array(swap).reshape(-1,2)<=5
 dump('swaps',[dict(changed=len(z),before=z[:,0].sum(),after=z[:,1].sum(),won=(~z[:,0]&z[:,1]).sum(),lost=(z[:,0]&~z[:,1]).sum())])
 dump('ball',[dict(eligible=len(ball),issued=np.isfinite(ball).sum(),hits=(np.array(ball)<=5).sum())])
if __name__=='__main__':main()
