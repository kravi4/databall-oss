from base import *
from scipy.special import rel_entr
def compare(p,t):
 m=(p+t)/2
 return (rel_entr(p,m)+rel_entr(t,m)).sum()/2,np.abs(p-t).sum()+abs((p-t)[:3].sum())
a,b=np.eye(6)[[0,4]]
np.testing.assert_allclose(compare(a,b),[np.log(2),3])
assert compare(a,a)==(0,0)
for gain in [-.8,0,.9]:
 # Coalitions of a recorded assister and shooter. Neither alone obtains
 # the interaction gain in this sensitivity game.
 def worth(s):return gain if len(s)==2 else 0
 assert np.isclose((worth({1})-worth(set())+worth({1,2})-worth({2}))/2,gain/2)
s=pd.read_csv(d/'collective.csv')
g=pd.read_csv(d/'composition.csv')
assert (s.rec>0).sum()==s.complementary.sum()+s.offset.sum()+((s.rec>0)&(s.peers<=0)&(s.total>0)).sum()
ids=pd.read_csv(v/'ids.csv')
r=s.merge(ids,on='id').merge(g,on='id')
r['benefit']=r.rec>0;r['team_positive']=r.total>0;r['significant_raw']=r.total>1.96*r.total_se
save(r.groupby(['season','tier','comp']).agg(n=('id','size'),recipient_up=('benefit','sum'),team_up=('team_positive','sum'),offset=('offset','sum'),both=('complementary','sum'),median_js=('js','median')).reset_index(),'annual')
print('positive recipient',r.benefit.sum(),'offset',r.offset.sum(),'both',r.complementary.sum())
print(r[r.id.isin([49781,8195,42947,27792,9686,8153,24659])][['id','src','rec','others','total','total_se','js','fga']].round(2).to_string(index=False))
print(q(f"""select count(*),countif(prevj is not null),sum(abs(assist_share)),sum(abs(decay_previous)) from '{d}/moves.parquet'""").fetchone())
# Case-independent shot-to-team linkage audit
assert not q(f"""select game_id,control from '{d}/moves.parquet' group by all having abs(sum(assist_share+shooter_share-gain))>1e-7""").fetchone()
for path in ['../boston/v1/claims.csv']:
 b=pd.read_csv(path);assert not b.certified.any() and not b.historical_admission.any()
print('Boston withheld, synthetic checks and linkage passed')
