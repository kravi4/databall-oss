"""Exploratory failure-driven iteration. Start at clip boundaries and reset on actual cut or track discontinuity."""
from links import *
from pack import pack
from evaluate import m
from oracles20 import scores
def filter_video(r):
 state={};z=[]
 for i,t in enumerate(r):
  if i==0 or t['segment']!=r[i-1]['segment']:state={}
  new={};a={}
  for n,k,x,y in t['p']:
   pos=np.array([x,y]);vel=np.zeros(2)
   if n in state and state[n][0]==k:
    _,l,v=state[n];pred=l+.2*v;res=pos-pred
    if np.linalg.norm(res)<9:pos=pred+.8*res;vel=v+1.4*res
   pos=np.clip(pos,[0,0],[94,50]);new[n]=(k,pos,vel);a[n]=pos.tolist()
  state=new;z.append(a)
 return pack(z,r)
def main():
 old=json.load(gzip.open('baseline/predictions.json.gz'))['v17'];pred={}
 for u in sorted(old):
  orig=json.load(gzip.open('runs/'+u+'.gz'))[0]
  pred[u]={k:filter_video(old[u] if k=='v17' else orig[k]) for k in ['v17','C','CF','v20']}
 with gzip.open('iteration/continuous.json.gz','wt') as f:json.dump(pred,f)
 d=read('fixture');out=[]
 for u,v in pred.items():
  for model,r in v.items():
   lab=d['data'][u]['labels'];sp=[s for s in d['spans'] if s['clip']==u and s['hz']==5];a=m(r)
   h,num,*_=scores(a,lab,sp,-2,0);issued=sum(len(a[i-2]) for i,l in enumerate(lab) if l and i>=2)
   out.append(dict(clip=u,model=model,source='SportVU' if u.startswith('00215') else 'Game Pulse',held=h,hits=num,issued=issued))
 dump('continuous',out)
 dump('continuous_summary',[dict(model=k,group=s,**{x:sum(r[x] for r in out if r['model']==k and (r['source']==s or s=='All')) for x in ['held','hits','issued']}) for k in ['v17','C','CF','v20'] for s in ['All','SportVU','Game Pulse']])
if __name__=='__main__':main()
