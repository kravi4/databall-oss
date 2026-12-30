from cue23 import *
def assignments(tr,tok,ids,context,horizon):
 # Maximal same-token team intervals. Multi-frame assignment with a null action.
 out=[{} for _ in tr];scores=[{} for _ in tr]
 for side in 'HA':
  def key(i):return tuple(sorted(tok[i,n] for n in tr[i] if n.startswith(side)))
  for _,group in itertools.groupby(range(len(tr)),key):
   g=list(group);names=[k[0] for k in key(g[0])]
   if len(g)<4 or len(names)<2:continue
   m=np.full((len(names),len(names)),-1e4);np.fill_diagonal(m,0)
   for j,n in enumerate(names):
    t=tok[g[0],n]
    if t not in ids:continue
    idx,q=ids[t];q=q[(idx>=g[0]-5*horizon)&(idx<=g[-1])][::2]
    if len(q)<3:continue
    for k,v in enumerate(names):
     if j==k or not all({n,v}<=set(context[i]['line']) for i in g):continue
     z=q[:,digit(v)]-q[:,digit(n)]
     if (z>.05).mean()>=.6:m[j,k]=min(3.,math.sqrt(len(q)))*np.mean(np.clip(z,-1,1))-.65
   a,b=linear_sum_assignment(-m)
   if any(m[j,k]<=0 for j,k in zip(a,b) if j!=k):continue
   for j,k in zip(a,b):
    if j==k:continue
    for i in g:out[i][names[j]]=names[k];scores[i][names[j]]=float(m[j,k])
 for r in out:assert set(r)==set(r.values())
 return out,scores
