from sensors import *
from verify20 import rows
from evaluate import m
from pathlib import Path
from collections import Counter
import hashlib
D=read('fixture');out=[];events=[];local=[];distances=[]
for u,dat in sorted(D['data'].items()):
 s=json.load(gzip.open('runs/'+u+'.gz'))[0]['v26'];pr=m(s);y=dat['labels'];M=json.load(gzip.open('measurements/'+u+'.gz'))
 for r in csv.DictReader(open('baseline/landmarks.csv')):
  if r['clip']!=u:continue
  q=[e[1] for e in M['events'] if e[0]==r['event']]
  if len(q)==1:
   delta=q[0]-(100*(int(r['ref_left'])+int(r['ref_right']))+100-400)
   j=int(np.clip(round((q[0]-100)/200),0,99));events.append([delta,delta-s[j]['phase']*1000])
 for span in D['spans']:
  if span['clip']!=u or span['hz']!=5:continue
  for h,i in enumerate(span['indices']):
   if i<2:continue
   j=i-2;Y=y[i]['true'];X=pr[j];names=sorted(set(X)&set(Y))
   if len(names)<2:continue
   b=s[j]['b'];a=y[i].get('ball')
   d=np.array([X[n][1] for n in names]);g=np.array([Y[n] for n in names])
   loc=np.linalg.norm(d-g,axis=1)
   local.append([h,np.mean(loc),np.linalg.norm((d-g).mean(0)),np.mean(abs(cdist(d,d)-cdist(g,g))[np.triu_indices(len(d),1)]),np.linalg.norm(s[j]['camera']),s[j]['phase']*1000,max(s[j]['swapProb'].values(),default=0),math.dist(a[:2],b[:2]) if a and b else np.nan])
   if not out or out[0]['clip']==u:
    for n,p,gt in zip(names,d,g):out.append(dict(clip=u,h=h,name=n,x=p[0],y=p[1],gx=gt[0],gy=gt[1],bx=b[0] if b else '',by=b[1] if b else ''))
dump('sample26',out)
a=np.array(local);q=[]
for j in sorted(set(a[:,0])):
 v=a[a[:,0]==j,1:]
 if len(v)>=3:q.append(dict(step=j,n=len(v),**dict(zip('error translation pair camera phase ambiguity ball'.split(),np.nanmedian(v,0)))))
dump('series26',q)
dump('sync26',[dict(model=k,n=len(x),median_ms=np.median(abs(x)),p90_ms=np.quantile(abs(x),.9)) for k,x in zip(['fixed','shifted'],np.array(events).T)])
w=rows('privileged26');q=[]
for k in sorted(set(r['mode'] for r in w)):
 z=[r for r in w if r['mode']==k]
 q.append(dict(model=k,fixed=sum(int(a['held']) for a in z if a['lag']=='-2'),best=sum(max(int(a['held']) for a in z if a['clip']==u) for u in set(a['clip'] for a in z))))
dump('shape26',q)
for k in [0,1]:print(k,Counter(a[0] for a in json.load(open('manifests/y%d.json'%k))))
print('timing',rows('sync26'))
print('verified prior releases')
for r in rows('scores'):
 if r['model'] in ['v%d'%j for j in range(14,26)]:assert r in list(csv.DictReader(open('control/scores.csv')))
