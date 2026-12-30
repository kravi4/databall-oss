"""Evaluation-side review task construction, never used at inference."""
from verify20 import rows
from features21 import *
def consensus(labels,nclass):
 y=np.asarray(labels);N,R=y.shape
 a=np.ones((N,nclass))*.2
 for r in range(R):
  for j,k in enumerate(y[:,r]):
   if k>=0:a[j,k]+=1
 a/=a.sum(1,keepdims=True)
 for _ in range(40):
  ll=np.tile(np.log((a.sum(0)+1)/(N+nclass)),(N,1))
  for r in range(R):
   ok=y[:,r]>=0;cm=np.ones((nclass,nclass))*.3+2*np.eye(nclass)
   cm+=a[ok].T@np.eye(nclass)[y[ok,r]];cm/=cm.sum(1,keepdims=True)
   ll[ok]+=np.log(cm[:,y[ok,r]].T)
  b=np.exp(ll-ll.max(1)[:,None]);a=b/b.sum(1,keepdims=True)
 return a
def review():
 old=sequences();d=read('fixture');q=rows('annotation_queue');used={(r['clip'],int(r['i'])) for r in q};audit=[];tot=Counter()
 for u,base in sorted(old.items()):
  a=json.load(gzip.open('frozen/runs/'+u+'.gz'))[0];tr=tracks(a['v21']);b=tracks(a['BCDF']);lab=d['data'][u]['labels']
  frames=json.load(open('measurements/'+u+'.json'))['frames'];priority=[]
  for i,r in enumerate(a['v21']):
   if i>=98 or not lab[i+2]:continue
   meta=lab[i+2]['true'];loc=tr[i];scores=[]
   for n,p in loc.items():
    if n not in meta or n not in b[i]:continue
    dist=math.dist(meta[n],p);pre=math.dist(meta[n],b[i][n]);score=r['risk'][n][0] or .5
    entropy=-score*math.log(max(score,1e-9))-(1-score)*math.log(max(1-score,1e-9))
    if r['source'][n]=='swap':
     mates=[m for m,src in r['source'].items() if src=='swap' and m[0]==n[0] and m!=n];assert len(mates)==1;dest=mates[0];tot['self_pointer']+=int(r['alternative'].get(n)==n)
     category=('lost' if pre<=5 else 'miss') if dist>5 else ('won' if pre>5 else 'retained')
     audit.append(dict(clip=u,index=i,player=n,alternate=dest,category=category,before=pre,after=dist,confidence=score))
     tot[category]+=1
     scores.append(2*entropy+min(abs(pre-dist)/5,5)+3*(category=='won'))
   if scores and (u,i) not in used:priority.append((max(scores),i))
  chosen=[]
  for score,i in sorted(priority,reverse=True):
   if len(chosen)==4:break
   if any(abs(k-i)<5 for k in chosen):continue
   chosen.append(i);_,n,pts,t,h=next(f for f in frames if f[0]==i)
   q.append(dict(clip=u,i=i,n=n,pts=pts,ms=t,sha=h,stratum='targeted',probability=''))
 assert tot['lost']==2800 and tot['won']==117 and len(audit)==4325
 dump('forensic',audit);dump('forensic_summary',[dict(tot)])
 np.random.default_rng(22).shuffle(q)
 dump('review_queue',q)
 dump('blind_queue',[{k:v for k,v in r.items() if k not in ['stratum','probability']} for r in q])
if __name__=='__main__':review()
