from paths22 import *
import json
z=np.load(O/'J.npz');r=np.load(O/'rows.npz');p=np.load(O/'pred.npz')
out={}
for a,b in [('2full','221'),('2static','2full'),('2game','2full'),('2game','221game'),('2game','2prior'),('1full','119')]:
 x=r[a];y=r[b];d=x[:,2]-y[:,2]
 out[a+'-'+b]=dict(gained=int((d>0).sum()),lost=int((d<0).sum()),pathsChanged=int((norm(p[a]-p[b]).max((1,2))>1e-6).sum()),by={str(i):int(d[z['call']==i].sum()) for i in range(1,5)})
for k in ['2full','2static','2game','221','1full']:
 e=norm(p[k]-take(z['x'],z['ids'][:,:int(k[0])]))
 out[k]=dict(instant=int((r[k][:,3]==0).sum()),tail=float(np.quantile(e.max((1,2)),.9)),median=float(np.median(r[k][:,3])/5))
print(out)
Path('evidence/diagnose.json').write_text(json.dumps(out,indent=2))
