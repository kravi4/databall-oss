"""060. Run only under the private, non-deployable study decision."""
from pathlib import Path
import duckdb,sys,os,eligibility
os.umask(0o077)
eligibility.verify()
if not __debug__:raise RuntimeError("Use unoptimized Python")
o=Path('../../var/basketball_intelligence')/sys.argv[1]
assert o.name.startswith('study060-') and '/' not in sys.argv[1]
o.mkdir()
d=duckdb.connect(config={'threads':3,'memory_limit':'5GB'})
q=d.execute
q("attach '../../var/databall.duckdb' as src (read_only)")
for folder,names in [('bi01a-v1',['links','lineups']),('bi01c-v3',['ledger','revised'])]:
 for k in names:q(f"create view {k} as from '../../var/basketball_intelligence/{folder}/{k}.parquet'")
q("""create table pos as select end_year::int season,teamid::bigint team,player_id::bigint pid,min(left(position,1)) rolecode
from src.main.season_rosters where end_year between 2015 and 2026 and left(position,1) in ('F','G','C') group by all having count(distinct left(position,1))=1;
create table names as select season,player_id pid,min(name) player from src.main.players where season between 2015 and 2026 group by all""")
q(f"copy (from names order by all) to '{o}/names.csv' (header)")
for y in range(2015,2027):
 print(y,flush=True)
 q(Path('sample.sql').read_text().replace('YEARVAL',str(y)))
 print(q('select count(*),countif(keep) from sample').fetchall(),flush=True)
 assert not q("select game_id,control from sample group by all having count(*)>1").fetchone()
 q(f"""copy (select season,comp,tier,count(*) total,countif(keep) retained,countif(keep and complete) placed from sample group by all order by all) to '{o}/flow{y}.csv' (header)""")
 q(f"""copy (select game_id,control,team,five,keep,complete from sample order by game_id,control) to '{o}/keys{y}.parquet' (format parquet)""")
 q(Path('contrast.sql').read_text())
 q(f"copy (from paired order by all) to '{o}/pairs{y}.parquet' (format parquet)")
 print(q('select count(*),sum(n1),sum(n0) from paired').fetchall(),flush=True)
