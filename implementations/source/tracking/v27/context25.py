"""Supplementary boundary recovery from historical negative-time detections."""
from run25 import *
from geometry21 import warp
def backward(u,seq,pr):
 a=json.load(open('cache/'+u+'.json'))['data']
 t={n:np.array([x,y]) for n,k,x,y in seq[0]['p']};H=pr[0]['H'];rows={};ok=0
 for j in range(-1,-151,-1):
  m=a.get(str(j+1),{}).get('cam')
  if not m or m[1]<=20 or m[2]<=.45 or str(j) not in a:break
  ok+=1
  if H is None or not t:continue
  H=np.array(H)@np.array(m[0]);p=[[x,y] for k,x,y,h,q in a[str(j)]['boxes'] if k==5 and q>.32 and h>26]
  if not p or np.linalg.cond(H)>1e6:t={};continue
  b=warp(H,p);b=b[np.all((b>=0)&(b<=[94,50]),axis=1)]
  dist=cdist(list(t.values()),b);names=list(t);t={}
  for r,c in zip(*linear_sum_assignment(np.minimum(dist,5.2))):
   if dist[r,c]<5 and min(np.delete(dist[:,c],r),default=99)>dist[r,c]+.5:t[names[r]]=b[c]
  rows[j]={n:y.tolist() for n,y in t.items()}
 return rows,ok
def main():
 pri=read('priors');q=[];ledger={};hist=[0,1,2,3,5,8,10,15,20,30]
 for u in sorted(pri):
  seq=json.load(gzip.open('runs/'+u+'.gz'))[0]['v25'];rows,ok=backward(u,seq,pri[u]);ledger[u]=rows
  for h in hist:q.append(dict(clip=u,requested=h,connected=min(ok,h*5)/5,named=len(rows.get(-5*h,{})) if h else len(seq[0]['p'])))
 dump('context25',q);json.dump(ledger,open('results/pre25.json','w'))
if __name__=='__main__':main()
