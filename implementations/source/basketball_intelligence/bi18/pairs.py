from common import *
import numpy as np, pandas as pd,sys
cols='n tp ts loss reb points ft tov s fg xg xp xz made assisted late threes z0 z1 z2 z3 z4 z5 z6'.split()
def ratio(x,y):
 return x/np.where(y>0,y,np.nan)
def metrics(arr):
 d=dict(zip(cols,arr.T))
 r=lambda x:100*ratio(x,d['n'])
 s=lambda x:ratio(x,d['s'])
 z=np.stack([s(d[f'z{k}']) for k in range(7)])
 a=dict(B01=r(d['points']),B02=r(d['s']),team=r(d['tp']),others=r(d['tp']-d['points']),
 other_FGA=r(d['ts']-d['s']),loss=r(d['loss']),rebounds=r(d['reb']),FTA=r(d['ft']),
 usage=r(d['s']+.44*d['ft']+d['tov']),share=ratio(d['s'],d['ts']),point_share=ratio(d['points'],d['tp']),
 fg100=r(d['fg']),ft100=r(d['points']-d['fg']),quality=s(d['xg']),personal=s(d['xp']),
 zone=s(d['xz']),context=s(d['xg']-d['xz']),execution=s(d['fg']-d['xg']),personal_res=s(d['fg']-d['xp']),
 eFG=s(d['fg'])/2,TS=ratio(d['points'],2*(d['s']+.44*d['ft'])),
 three=s(d['threes']),late=s(d['late']),assist_marks=s(d['assisted']),unmarked=s(d['made']-d['assisted']),
 hhi=(z*z).sum(0),entropy=-(z*np.log(np.maximum(z,1e-30))).sum(0))
 a.update({f'z{k}':z[k] for k in range(7)})
 return a
def floor(n,g,e):return (n>=200)&(g>=10)&(e>=8-1e-10)
def group(code,x,length):return np.bincount(code,weights=x,minlength=length)
def generate(year,db):
 q=db.execute
 ids=q(f"from '{out}/ids.parquet' where season={year} order by id").df()
 examples=q(f"""select distinct id from '{old}/results/examples.csv' e join '{out}/ids.parquet' d using(team,i,j) where season=year and year={year} and tier='strict' and comp='regular_season'""").fetchall()
 b=q(f"""select * exclude(game_id),game_id::int gid from '{out}/block{year}.parquet' order by id,game_id,arm,k,h1,h2,h3,rep""").df()
 start=np.r_[True,(np.diff(b.gid)!=0)|(np.diff(b.id)!=0)]
 g=start.cumsum()-1
 pid=b.id.to_numpy()[start]-ids.id.iloc[0]
 game=b.gid.to_numpy()[start]
 L=len(pid);P=len(ids)
 assert np.array_equal(np.unique(pid),np.arange(P))
 arm=b.arm.to_numpy().astype(int)
 n=b.n.to_numpy(float)
 mat=b[cols].to_numpy(float)
 results=[]
 for mode in ['raw','game','role','tight','exact']:
  if mode=='raw':w=np.ones(len(n))
  else:
   fields=['id','gid']+({'game':[],'role':['k'],'tight':['k','h1','h2'],'exact':['k','h1','h2','h3']}[mode])
   ctx=b.groupby(fields,sort=False,dropna=False).ngroup().to_numpy()
   den=group(ctx*2+arm,n,2*(ctx.max()+1)).reshape(-1,2)
   w=den.min(1)[ctx]/den[ctx,arm]
   if mode!='game':w[b.k.to_numpy()<1]=0
  # (game,arm,feature)
  a=np.stack([group(2*g+arm,x*w,2*L) for x in mat.T],axis=1).reshape(L,2,-1)
  if mode!='raw': assert np.allclose(a[:,0,0],a[:,1,0])
  rec=ids[['id','season','team','i','j','comp','tier']].copy()
  rec['mode']=mode
  m=[];ok=np.ones(P,bool);sok=ok.copy()
  agg=lambda x:group(pid,x,P)
  influence={}
  for side in range(2):
   h=a[:,side,:]
   z=np.stack([agg(x) for x in h.T],axis=1)
   ex=agg(group(g,n*((w>0)&(arm==side)),L))
   games=agg(h[:,0]>0)
   ess=ratio(z[:,0]**2,agg(h[:,0]**2))
   ok &=floor(ex,games,ess)
   sok &=z[:,8]>=20-1e-9
   for key,x in zip(['controls','mass','games','ess','FGA'],[ex,z[:,0],games,ess,z[:,8]]):rec[key+str(side)]=x
   m.append(metrics(z))
   for key,ix in [('team',1),('B01',5),('B02',8),('quality',10),('execution',9)]:
    base=8 if key in ('quality','execution') else 0
    val=h[:,ix]-(h[:,10] if key=='execution' else 0)
    err=ratio((1 if base else 100)*val-h[:,base]*m[-1][key][pid],z[:,base][pid])
    influence[key]=influence.get(key,0)+(2*side-1)*err
  if mode in ('raw','role'):
   assert np.array_equal(ok,ids['raw_ok' if mode=='raw' else 'matched_ok']),mode
   for k in ['01','02']:
    assert np.allclose((m[1]['B'+k]-m[0]['B'+k])[ok],ids[('raw' if mode=='raw' else 'm')+k][ok])
  rec['supported']=ok;rec['shot_ok']=sok&ok
  volume=True;values={}
  for key in m[0]:
   if key=='quality':volume=False
   mask=ok if volume else ok&sok
   for side in range(2):values[key+str(side)]=np.where(mask,m[side][key],np.nan)
   values[key]=values[key+'1']-values[key+'0']
   if key in influence:
    ng=agg(a[:,:,0].sum(1)>0)
    values[key+'_se']=np.where(mask,np.sqrt(agg(influence[key]**2)*ng/np.maximum(1,ng-1)),np.nan)
  values['TV']=sum(abs(values[f'z{z}']) for z in range(7))/2
  results.append(pd.concat([rec,pd.DataFrame(values)],axis=1))
  if mode=='role':
   for (num,) in examples:
    ix=(pid==num-ids.id.iloc[0])&(a[:,0,0]>0)
    np.savez_compressed(out/f'focus{num}.npz',a=a[ix],game=game[ix])
  del a
 r=pd.concat(results,ignore_index=True)
 db.register('measurements',r)
 q(f"copy measurements to '{out}/pair{year}.parquet' (format parquet)")
 db.unregister('measurements')
 print(year,r.groupby('mode').supported.sum().to_dict(),flush=True)
if __name__=='__main__':
 import time
 db=connect()
 for y in range(2015,2027):
  while not str(y)+' (' in Path('evidence/B-blocks.log').read_text():
   if 'Traceback' in Path('evidence/B-blocks.log').read_text():raise ValueError
   time.sleep(2)
  generate(y,db)
