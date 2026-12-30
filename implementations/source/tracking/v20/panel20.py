"""Generate measurement audit and a blinded sampling frame from video features only."""
from links import *
from scipy.spatial.distance import cdist
def run():
 manifest=json.load(open('inputs/manifest.json'));queue=[];population=[];summary=[]
 for u in sorted(c['id'] for c in manifest):
  frames=read('native/'+u)['frames'];times=np.array([x['ms'] for x in frames])
  meta=json.load(open('measurements/'+u+'.json'))
  z=np.load('measurements/'+u+'.npz');ix=z['ix'];cam=np.load('measurements/'+u+'.npy')
  signals=json.load(gzip.open('measurements/'+u+'.gz'))
  groups=defaultdict(list)
  for i,n,pts,t,h in meta['frames']:
   boxes=ix[ix[:,0]==i];xy=boxes[:,6:8];d=cdist(xy,xy);np.fill_diagonal(d,np.inf)
   crowded=np.min(d,initial=np.inf)<22
   stratum='crowded' if crowded else ('sparse' if len(xy)<7 else 'ordinary')
   groups[stratum].append(dict(clip=u,i=i,n=n,pts=pts,ms=t,sha=h,stratum=stratum))
  rng=np.random.default_rng(20+int(u.replace('_','')))
  for key,r in groups.items():
   for k in rng.choice(len(r),min(3,len(r)),replace=False):
    queue.append(dict(**r[k],probability=min(3,len(r))/len(r)))
  summary.append(dict(clip=u,frames=len(frames),seconds=meta['elapsed'],teacher=len(meta['teacher']),patches=len(ix),matched=meta['matched'],high=int(sum(z['quality']>.42)),active_cam=int(sum(cam[:,4]>0)),events=len(signals['events']),anchors=len(signals['anchors'])))
 dump('annotation_queue',queue);dump('visual',summary)
 for r in csv.DictReader(open('baseline/video_catalog.csv')):
  yr=r['Season'];t=[x for x in csv.DictReader(open('baseline/inventory20.csv')) if x['quality']!='empty' and x['game'][3:5]==yr[2:4]]
  population.append(dict(season=yr,schedule=r['Schedule'],video_listed=r['Cataloged'],tracked=len(t),overlap=sum(int(a['listed']) for a in t),development=sum(a['role']=='development' for a in t),training_pool=sum(a['role']=='motion' for a in t),new_test=0))
 dump('population',population)
if __name__=='__main__':run()
