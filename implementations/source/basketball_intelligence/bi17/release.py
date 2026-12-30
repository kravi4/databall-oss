import csv,json,os,duckdb,inventory,eligibility
from pathlib import Path
os.umask(0o077)
eligibility.verify()
inventory.verify()
base=inventory.base; a=base/'results'; b=base/'repeat'
q=duckdb.connect(config={'threads':2}).execute
for f in ('coverage.csv','examples.csv'):
 x=list(csv.DictReader((a/f).open()));y=list(csv.DictReader((b/f).open()))
 assert len(x)==len(y)
 for l,r in zip(x,y):
  for k in l:
   if l[k]!=r[k]:assert abs(float(l[k])-float(r[k]))<1e-9,(k,l[k],r[k])
q(f"create view orig as from '{a}/local.parquet'; create view rep as from '{b}/local.parquet'")
assert q('select count(*) from orig').fetchone()==q('select count(*) from rep').fetchone()
assert not q('select * exclude(m01,m02) from orig except all select * exclude(m01,m02) from rep').fetchone()
print(q('select max(abs(x.m01-y.m01)),max(abs(x.m02-y.m02)) from orig x join rep y using(season,team,i,j,tier,comp)').fetchall())
assert not q('select * from orig x join rep y using(season,team,i,j,tier,comp) where abs(x.m01-y.m01)>1e-9 or abs(x.m02-y.m02)>1e-9').fetchone()
q(f"""create view names as from '{base}/names.csv';
copy (select 'Exploratory, retrospective, noncausal' as scope,o.season,o.team,o.comp,o.tier,o.i source_id,x.player as source_name,o.j recipient_id,y.player as recipient_name,
raw_ok,matched_ok,n1 raw_on,n0 raw_off,g1 raw_on_games,g0 raw_off_games,e1 raw_on_game_ess,e0 raw_off_game_ess,raw01 raw_points_per100_diff,raw02 raw_fga_per100_diff,
a matched_on,b matched_off,gm matched_games,em matched_game_ess,mass matched_weight,m01 matched_points_per100_diff,m02 matched_fga_per100_diff
from orig o left join names x on o.season=x.season and o.i=x.pid left join names y on o.season=y.season and o.j=y.pid
where raw_ok or matched_ok order by o.season,o.comp,o.tier,o.team,o.i,o.j) to '{base}/private_pairs.csv' (header)""")
print(q("select count(*),countif(m01<0),countif(m02<0) from orig where tier='strict' and comp='regular_season' and matched_ok").fetchone())
print(q(f"select count(*),countif(source_name is null or recipient_name is null) from '{base}/private_pairs.csv'").fetchone())
print(q(f"select sum(total),sum(retained),sum(placed) from '{a}/coverage.csv'").fetchone())
Path('output.json').write_text(json.dumps({str(f):eligibility.sha(f) for f in [*sorted(a.glob('*')),base/'private_pairs.csv']},indent=2))
