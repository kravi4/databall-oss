from verify import *
db=connect()
r=db.execute(f"from '{out}/search.parquet' where overall<=5 order by overall").df()
for _,x in r.iterrows():
 prepare(db,x.season)
 ev,g,l=recount(db,x)
 print(x.overall,x.srcname,x.dstname,x.metric,len(ev),l,flush=True)
