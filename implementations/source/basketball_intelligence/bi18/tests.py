from pairs import *
from tempfile import TemporaryDirectory
import subprocess,json,hashlib,platform
assert floor(200,10,8) and not any([floor(199,10,8),floor(200,9,8),floor(200,10,7)])
a=np.zeros((2,len(cols)))
for k,v in dict(n=[200,200],points=[8,10],tp=[211,219],s=[20,20],fg=[8,10],xg=[7,9],xz=[5,6],z0=[0,0],z1=[20,20],ts=[175,180]).items():a[:,cols.index(k)]=v
m=metrics(a)
assert np.isclose(np.diff(m['quality']),.1) and np.isclose(np.diff(m['execution']),0)
for k in m:assert np.allclose(metrics(a[::-1])[k],m[k][::-1],equal_nan=True)
assert np.isnan(metrics(np.zeros_like(a))['quality']).all()
q=connect().execute
assert q(f"from '{out}/replacements.csv' where ngame<10 or least(a,b)<200 or ess<8 or rep=i or rep=j limit 1").fetchone() is None
assert not q(f"select id,rep from '{out}/replacements.csv' group by all having count(*)<>1").fetchone()
assert not q(f"select * from '{out}/examples.csv' where failed>100 or low>high").fetchone()
assert q(f"select count(*) from '{out}/coverage.csv'").fetchone()[0]==240
assert not q(f"""select * from '{out}/directions.parquet' where i=j or abs(team-B01-others)>1e-7 or abs(TV)>1.000001 or (not shot_ok and quality is not null)""").fetchone()
# Regenerate summary tables in an isolated directory from the frozen per-year panels.
with TemporaryDirectory(dir=out.parent) as t:
 p=Path(t)
 for x in [*out.glob('pair*.parquet'),*out.glob('focus*.npz'),out/'ids.parquet']:
  os.link(x,p/x.name)
 src=Path('summary.py').read_text().replace('db=connect();',f'out=Path("{p}");db=connect();')
 subprocess.run([sys.executable,'-B','-c',src],check=True,stdout=subprocess.DEVNULL)
 for name in ['examples','comparisons','coverage','pooled']:
  x,y=[pd.read_csv(d/(name+'.csv')) for d in [p,out]]
  pd.testing.assert_frame_equal(x,y,check_exact=False,rtol=1e-9,atol=1e-9)
 for l,r in [(p,out),(out,p)]:
  assert not q(f"from '{l}/directions.parquet' except all from '{r}/directions.parquet'").fetchone()
print('Replayed summaries, exact bidirectional EXCEPT ALL. Floors, abstention, reversal, conservation, replacement keys and 240 coverage cells passed.')
print(platform.platform(),sys.version,duckdb.__version__,np.__version__,pd.__version__)
