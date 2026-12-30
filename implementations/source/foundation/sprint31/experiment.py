from bundle import *
for j in [1205,1206,1210]:
 f=dict(np.load(R/f'dev{j}.npz'))
 p=bundle(f,True)[0]
 e=np.linalg.norm(geo.project(p[None],f['uv'][None])[0]-f['X'],axis=-1).max(-1)
 for i in range(0,201,20):
    print(j,i,round(e[i],2),int(f['key'][i,82:].sum()),np.isfinite(f['key'][i,:45]).sum(),f['h'][i,:3].round(2),p[i,:3].round(2))
