from features21 import *
from sensors import clock
from verify20 import rows
def run():
 C=[];B=[];coverage=[];rec=read('fixture')['data'];pri=read('priors')
 for u,seq in sequences().items():
  # Use only the cached sparse OCR readings. Withhold every third reading by time.
  o={int(r['i']):int(float(r['raw'])) for r in rows('clocks') if r['clip']==u and r['raw']}
  order=sorted(o);test=order[::3];train=[i for i in order if i not in test]
  if len(train)>=2:
   dec,_=clock({str(i):[f'{o[i]//60}:{o[i]%60:02d}'] for i in train})
   for t in test:
    if t not in dec:continue
    a=train[np.argmin(abs(np.array(train)-t))];truth=o[t]-.35
    C.append(dict(clip=u,i=t,nearest=max(0,abs(o[a]-o[t])-.5),running=max(0,abs(o[a]-.2*(t-a)-o[t])-.5),state=max(0,abs(dec[t][0]-truth)-.5)))
  pts=[p['b'] for p in pri[u]]
  for j,l in enumerate(rec[u]['labels']):
   if not l or not l.get('ball'):continue
   i=j-2;b=pts[i] if i>=0 else None;fill=None
   if i>=0 and not b:
    a=next((a for a in range(i-1,max(i-5,-1),-1) if pts[a]),None);h=next((h for h in range(i+1,min(i+5,100)) if pts[h]),None)
    if a is not None and h is not None and h-a<=5 and len(set(q['segment'] for q in seq[a:h+1]))==1:
     p=np.array(pts[a][:2]);q=np.array(pts[h][:2])
     if np.linalg.norm(p-q)<=10*(h-a):fill=p+(q-p)*(i-a)/(h-a)
   for k,y in [('v22',b),('short',b if b else fill)]:
    ok=y is not None and len(y)>=2
    B.append((k,ok,math.dist(y[:2],l['ball'][:2])<=5 if ok else False))
 if C:dump('clock_holdout',C)
 dump('ball_extra',[dict(model=k,n=len(B)//2,issued=sum(a for j,a,_ in B if k==j),hits=sum(b for j,_,b in B if k==j)) for k in ['v22','short']])
 print(len(C),[(k,np.mean([a[k] for a in C])) for k in ('nearest','running','state')])
if __name__=='__main__':run()
