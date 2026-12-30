from verify20 import rows
from links import *
def main():
 z=rows('visual');print('native, teacher, patches, matched, seconds, events, anchors',*[round(sum(float(r[k]) for r in z),2) for k in ['frames','teacher','patches','matched','seconds','events','anchors']])
 for i in range(3):
  x=[r for r in rows('segmentation') if int(r['fold'])==i];n=sum(int(r['eligible']) for r in x)
  print('fold',i,'train',x[0]['train_masks'],'test',sum(int(r['n']) for r in x),'IoU',round(np.average([float(r['iou']) for r in x],weights=[int(r['n']) for r in x]),4),'valid',n,'px',*[round(sum(float(r[k]) for r in x)/n,3) for k in ['base','model']])
 print('applied B, D, E, F, seconds',*[round(sum(float(r[k]) for r in rows('performance')),2) for k in ['masks','switches','phase','fills','seconds']])
 print('first failures',dict(Counter(r['reason'] for r in rows('breaks') if r['model']=='v20')))
 for k in ['prior','corrected','box','contact']:
  e=[float(r[k]) for r in rows('manual') if r[k]];print('manual',k,len(e),np.mean(e))
 for k in ['unique_error_ms','nearest_oracle']:
  e=[abs(float(r[k])) for r in rows('events') if r[k]]
  print(k,len(e),np.median(e) if len(e) else None)
 for i in ['0','1']:
  x=[r for r in rows('initialized') if r['init']==i];print('seed',i,*[sum(int(a[k]) for a in x) for k in ['held','hits','run']])
 if Path('results/filled.csv').exists():
  a=rows('filled');print('gate on video',len(a),sum(float(r['error'])<=5 for r in a),np.mean([float(r['prob']) for r in a]))
 a=rows('tactics')
 print('matched 10',len(a),*[round(np.mean([float(r[k]) for r in a]),5) for k in ['assignment','nearest','spacing','paint','within4']])
 print('queue',len(rows('annotation_queue')))
 print('weighted RMSE, signed change and relative gain on common issued support')
 d=read('fixture');base=json.load(gzip.open('baseline/predictions.json.gz'))['v17'];common=[]
 for u,c in sorted(d['data'].items()):
  a=json.load(gzip.open('runs/'+u+'.gz'))[0]
  for i,r in enumerate(c['labels']):
   if i<2 or not r:continue
   preds=[{n:[x,y] for n,k,x,y in z[i-2]['p']} for z in [base[u],a['v18'],a['v19'],a['v20']]]
   for n,p in r['true'].items():
    if all(n in z for z in preds):common.append([math.dist(z[n],p) for z in preds])
 err=np.sqrt((np.square(common)).mean(0))
 print(len(common),*err,err[-1]-err[0],1-err[-1]/err[0])
if __name__=='__main__':main()
