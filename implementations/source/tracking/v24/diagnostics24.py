from evaluate import m
from links import *
from verify20 import rows
def run():
 d=read('fixture');t=[];details=[];cand=[];sp=[];z=defaultdict(Counter)
 for u,c in sorted(d['data'].items()):
  v=json.load(gzip.open('runs/'+u+'.gz'))[0];lab=c['labels']
  seq=m(v['v24']);base=m(v['TDCG'])
  for s in d['spans']:
   if s['clip']!=u or s['hz']!=5:continue
   start=s['indices'][0]-2;seg=v['v24'][max(start,0)]['segment']
   age=0
   for j in reversed(range(start)):
    if v['v24'][j]['segment']!=seg:break
    age+=1
   sp.append(dict(clip=u,poss=s['id'],age=age/5,spans=len(s['ids'])))
  for i,r in enumerate(v['v24']):
   if i>=98 or not lab[i+2]:continue
   for n,pos in lab[i+2]['true'].items():
    if n not in seq[i]:continue
    x=math.dist(pos,seq[i][n][1]);y=math.dist(pos,base[i][n][1]);source='direct' if n in r['alternative'] else 'neighbor'
    if abs(x-y)>1e-7 or source=='direct':
     details.append(dict(clip=u,frame=i,player=n,source=source,incoming=next((k for k,w in r['alternative'].items() if w==n),n),before=y,after=x))
     z[source].update(n=1,loss=int(y<=5<x),win=int(x<=5<y))
  for k in ['prefix0','prefix1','prefix2','prefix5','prefix10','prefix20','v24','TDCG']:
   pred=m(v[k]);changes=0
   for i in range(1,len(pred)):
    if v[k][i]['segment']==v[k][i-1]['segment']:
     changes+=sum(pred[i][n][0]!=pred[i-1][n][0] for n in set(pred[i])&set(pred[i-1]))
   cand.append((k,changes))
 dump('changes',details or [dict(clip='',frame='',player='',source='none',incoming='',before='',after='')]);dump('direct',[dict(mode=k,**a) for k,a in z.items()] or [dict(mode="none",n=0,loss=0,win=0)]);dump('preroll',sp)
 for h,k in zip([0,1,2,5,10,20,30,-1],['prefix0','prefix1','prefix2','prefix5','prefix10','prefix20','v24','TDCG']):
  a=next(r for r in rows('scores') if r['model']==k and r['group']=='All')
  t.append(dict(history=h,model=k,available=sum(s['age']>=h for s in sp),jumps=sum(b for c,b in cand if c==k),hits=a['hits'],held=a['success'],entry=a['started']))
 dump('prefix',t)
 assert sum(a['win']-a['loss'] for a in z.values())==sum(int(q['hits'])*(1 if q['model']=='v24' else -1) for q in rows('scores') if q['group']=='All' and q['model'] in ('v24','TDCG'))
 # coverage by point in the archive
 catalog={r['game']:r for r in rows('inventory')};man=json.load(open('inputs/manifest.json'))
 for k,r in catalog.items():
  r.update(clips=sum(q['game']==k for q in man),local_raw='unavailable',new_test=0)
 dump('acquisition',list(catalog.values()))
 valid=[r for r in catalog.values() if r['quality']!='empty'];assert len(valid)==1298 and sum(int(r['listed']) for r in valid)==1133
if __name__=='__main__':run()
