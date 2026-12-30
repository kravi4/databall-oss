from base import *
s=pd.read_csv(d/'swaps.csv')
g=q(f"""select id,game_id,sum(m) w,sum(m*(points1/n1-points0/n0)) diff from '{d}/swaps.parquet' group by all order by all""").df()
res=[]
for r in s[s.supported].itertuples():
 a=g[g.id==r.id]
 assert np.isclose(100*a['diff'].sum()/a.w.sum(),r.rate)
 se=np.sqrt(((100*a['diff']-r.rate*a.w)**2).sum()*r.games/(r.games-1))/a.w.sum()
 res.append([r.id,r.rate,se,r.rate-1.96*se,r.rate+1.96*se])
 for path in d.glob(f'case-{r.id}-*/report.md'):
  path.write_text(path.read_text().split('Approximate replacement interval')[0].rstrip()+f'\n\nApproximate replacement interval [{r.rate-1.96*se:+.2f}, {r.rate+1.96*se:+.2f}] from paired games. The eligible lineup mix changes in this analysis.\n')
save(pd.DataFrame(res,columns='id rate se lower upper'.split()),'swap_intervals')
print(len(res),'supported')
