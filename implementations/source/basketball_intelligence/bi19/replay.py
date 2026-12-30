from common import *
import tempfile,subprocess,sys,shutil,pandas as pd,numpy as np,platform
db=connect()
db.execute("set preserve_insertion_order=true; set threads=3")
print(sys.version,platform.platform(),duckdb.__version__,pd.__version__,np.__version__,flush=True)
with tempfile.TemporaryDirectory(dir='.') as code,tempfile.TemporaryDirectory(dir=out.parent) as tmp:
 root=Path(code)
 (root/'common.py').write_text(Path('common.py').read_text().replace("out=base/'bi19-v1'",f"out=Path('{tmp}')"))
 for script in ['castle','shooting','network','chain','propagation','diagnostics','sensitivity']:
  p=script+'.py'
  shutil.copy(p,root/p)
  subprocess.run([sys.executable,'-B',str(root/p)],check=True,stdout=subprocess.DEVNULL)
  print(script,'rebuilt',flush=True)
 for f in sorted(Path(tmp).iterdir()):
  a=out/f.name
  if f.suffix=='.csv':
   x,y=(pd.read_csv(t) for t in (a,f))
   pd.testing.assert_frame_equal(x,y,check_exact=False,atol=1e-7,rtol=1e-7)
  elif f.suffix=='.npz':
   x,y=np.load(a),np.load(f)
   assert set(x)==set(y)
   for k in x:np.testing.assert_allclose(x[k],y[k],atol=1e-8,rtol=1e-8)
  else:
   key='game_id,action_id' if f.name.startswith(('actions','shot','changes')) else 'game_id,control'
   schema=db.execute(f"describe from '{a}'").fetchall()
   assert schema==db.execute(f"describe from '{f}'").fetchall()
   for t in [a,f]:
    assert not db.execute(f"select {key} from '{t}' group by all having count(*)>1").fetchone()
   tests=[]
   for k,typ,*_ in schema:
    l,r=f'x."{k}"',f'y."{k}"'
    eq=f'{l} is not distinct from {r}'
    if typ in ('DOUBLE','FLOAT'):eq+=f' or coalesce(abs({l}-{r})<=1e-7,false)'
    tests.append('('+eq+')')
   assert not db.execute(f"from '{a}' x full join '{f}' y using({key}) where not ("+' and '.join(tests)+') limit 1').fetchone(),f.name
  print(f.name,'passed',flush=True)
