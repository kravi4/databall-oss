from bundle import *
for j in [1205,1206,1210]:
 f=dict(np.load(R/f'dev{j}.npz'))
 for h in [False,True]:
    p,diag=bundle(f,h)
    e=np.linalg.norm(geo.project(p[None],f['uv'][None])[0]-f['X'],axis=-1)
    print(j,h,np.percentile(e,[50,95]),np.mean(e.max(1)>3),diag[-2:])
