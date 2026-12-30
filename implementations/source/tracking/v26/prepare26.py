import json,gzip,glob,os
for p in sorted(glob.glob('archive/*.gz')):
 a=json.load(gzip.open(p));v=json.load(gzip.open(os.environ['B']+'/runs/'+p[8:]))[0];a['v25']=v['v25'];json.dump(a,gzip.open(p,'wt',compresslevel=1))
