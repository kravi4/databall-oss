import numpy as np
def score(p,a,call):
 e=np.linalg.norm(p-a,axis=-1)
 assert e.shape==a.shape[:-1] and np.isfinite(e).all()
 ok=e<=5
 rows=np.stack([np.mean(e**2,(1,2)),ok.mean((1,2)),ok.all((1,2)),np.where(ok.all((1,2)),40,(~ok.all(2)).argmax(1)),(np.linalg.norm(np.diff(p,axis=1),axis=-1)>3.14).mean((1,2))],1)
 return rows,dict(zip(['rmse','named','strict','first','speed','rotation'],[np.sqrt(rows[:,0].mean()),*rows.mean(0)[1:],rows[call==3,2].mean()]))
