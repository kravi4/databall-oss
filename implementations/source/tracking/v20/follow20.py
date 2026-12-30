"""Post-score diagnostic. Snapshot ambiguous assignments, rerun without primary reciprocal threshold."""
from sensors import *
from oracles20 import scores,m
from pack import pack
def main():
 old=json.load(gzip.open('baseline/predictions.json.gz'))['v17'];out=[]
 pred={}
 for u,seq in sorted(old.items()):
  sig=json.load(gzip.open('measurements/'+u+'.gz'));pred[u]={}
  for mode in ['raw','reciprocal','persistent']:
   z=[];changed=0
   for i,r in enumerate(seq):
    l={};ids=sig['identity'][i]
    for n,k,x,y in r['p']:
     dest=ids[n]
     if mode!='raw' and ids.get(dest)!=n:dest=n
     if mode=='persistent' and (i==0 or i==99 or any(sig['identity'][j].get(n)!=dest or sig['identity'][j].get(dest)!=n or seq[j]['segment']!=r['segment'] for j in [i-1,i+1])):dest=n
     assert dest not in l
     l[dest]=[x,y];changed+=dest!=n
    z.append(l)
   pred[u][mode]=pack(z,seq),changed
 with gzip.open('iteration/identity.json.gz','wt') as f:json.dump(pred,f)
 d=read('fixture')
 for u,items in pred.items():
  for mode,(a,c) in items.items():
   h,v,*_=scores(m(a),d['data'][u]['labels'],[s for s in d['spans'] if s['clip']==u and s['hz']==5],-2,0)
   out.append(dict(clip=u,mode=mode,changes=c,success=h,hits=v))
 dump('posthoc',out)
 dump('posthoc_total',[dict(mode=mode,**{k:sum(r[k] for r in out if r['mode']==mode) for k in ['changes','success','hits']}) for mode in sorted({r['mode'] for r in out})])
if __name__=='__main__':main()
