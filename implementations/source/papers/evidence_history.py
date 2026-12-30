"""Generate study 038 from sealed aggregate tables only."""
from pathlib import Path
import hashlib,json,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
out=root/'var/history_ab_r2'
d=root/'papers/038-history'
def build():
    manifest=json.loads((out/'sha256.json').read_text())
    hashes={}
    def read(key):
        p=out/(key+'.csv')
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        assert manifest[p.name]==h
        hashes[str(p.relative_to(root))]=h
        return pd.read_csv(p)
    log=['# Study 038 | Aggregate experimental evidence','Exploratory historical reconstruction. No independent gold standard or prospective holdout. Do not infer a causal effect from completed deals.']
    for k in 'annual proxy tiers window external blind_checks roster_holdout negative reporting thresholds models calibration ipw variants collisions bridge_summary refits focus benchmark scenario duration persistence integrity forecast_stress salary_detail injury_units totals official_sources'.split():
        g=read(k)
        log+=['## '+k,'~~~csv',g.to_csv(index=False),'~~~']
    (d/'materials/experimental_log.md').write_text('\n\n'.join(log))
    def table(file,heads,rows):
        body=['\\begin{center}\\small\\begin{tabular}{l'+'r'*(len(heads)-1)+'}\\toprule',
              ' & '.join(heads)+r'\\ \midrule']
        for row in rows:body.append(' & '.join(map(str,row)).replace('_',r'\_')+r'\\')
        (d/(file+'.tex')).write_text('\n'.join(body+[r'\bottomrule\end{tabular}\end{center}'])+'\n')
    annual=read('annual')
    table('season',['End','Legs','60 days','Extra','NBA','Text','Either'],annual[['season','legs','baseline','extra','external_n','documents','any_doc']].astype(int).values)
    a=read('external').merge(read('blind_checks'),on='domain')
    table('links',['Domain','Queue','Proposed','Agree','IDs','Other leads'],[[r.domain,r.n,r.proposals,int(r.agreements),r.ids,int(r.new_leads)] for r in a.itertuples()])
    w=read('window')
    b=read('benchmark')
    t=read('thresholds')
    m=read('models').merge(t[t.threshold==.99],on='model')
    table('model',['Rule','Brier','Log loss','Slope','Linked','Recall'],[[r.model,f'{r.brier:.6f}',f'{r.logloss:.5f}',f'{r.slope:.2f}',r.accepted,f'{r.recall:.3f}'] for r in m.itertuples()])
    g=b[(b.group=='all')&(b.panel=='strict')&(b.task=='actual_pra')].iloc[:13]
    assert len(g)==13
    table('versions',['Archive','RMSE','Change','Lower','Upper'],[[f'V{i+1}',*[f'{x:.5f}' for x in [r.rmse,r.delta,r.low,r.high]]] for i,r in enumerate(g.itertuples())])
    ss=b[(b.reference=='base')&(b.model=='joint')&(b.panel=='strict')]
    table('ablation',['Outcome','Subset','N','Base','Joint','Change'],[[r.task,r.group,r.n,*[f'{x:.5f}' for x in [r.control,r.rmse,r.delta]]] for r in ss.itertuples() if r.task=='actual_pra' or r.group=='all'])
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#90a4ae','text.color':'#153449','axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':10})
    blue='#163e5d';sea='#008779';red='#b34e31'
    f,axes=plt.subplots(2,2,figsize=(9,6.1),layout='constrained')
    ax,ay,az,at=axes.ravel()
    ax.bar(annual.season,annual.baseline,color=blue,label='Original')
    ax.bar(annual.season,annual.extra,bottom=annual.baseline,color=sea,label='Proposed')
    ax.plot(annual.season,annual.legs,color=red,marker='.',label='All legs')
    ax.set_title('A    Movement evidence by season');ax.legend(frameon=False,fontsize=8,ncol=3,loc='upper center');ax.set_ylim(0,220)
    ay.plot(w.w,w.linked,'o-',color=blue);ay.set_title('B    Exact links by lookback');ay.set_xlabel('Days of prior evidence');ay.set_ylabel('Legs before conflict review')
    r=read('reporting');az.bar(r.season,100*r.reports/r.n,color=sea);az.set_title('C    Named reports before tip');az.set_ylabel('Team-games (%)')
    for key,color in [('fs',blue),('joint',sea),('tree',red)]:
        v=t[t.model==key];at.plot(range(5),v.recall,'o-',label=key,color=color)
    at.set_xticks(range(5),['.95','.975','.99','.995','.999']);at.set_xlabel('Acceptance threshold');at.set_ylim(-.03,1);at.set_title('D    Recall against inherited IDs');at.legend(frameon=False,ncol=3,fontsize=8)
    f.savefig(d/'forest.pdf');plt.close(f)
    f,(ax,ay)=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    c=read('calibration')
    for key,color in [('joint',sea),('fs',blue),('tree',red)]:
        v=c[c.model==key];ax.scatter(v.prob,v.freq,s=14+np.sqrt(v.n)*2,label=key,color=color,alpha=.7)
    ax.plot([0,1],[0,1],':',color='gray');ax.set_title('A    Candidate calibration');ax.set_xlabel('Mean probability');ax.set_ylabel('Proxy frequency');ax.legend(frameon=False)
    v=b[(b.task=='actual_pra')&(b.panel=='strict')&(b.group=='all')&(b.reference=='base')&(b.model!='past_mean')]
    ay.axvline(0,color='gray',ls=':');ay.errorbar(v.delta,range(len(v)),xerr=[v.delta-v.low,v.high-v.delta],fmt='o',capsize=4,color=red)
    ay.set_yticks(range(len(v)),['Moves','Injury','Both']);ay.set_ylim(-.6,2.6);ay.set_title('B    Strict arrival error change');ay.set_xlabel('PRA RMSE change (positive is worse)')
    f.savefig(d/'diagnostic.pdf');plt.close(f)
    for p in d.glob('*.pdf'):
        if p.name!='main.pdf':shutil.copy(p,d/'materials')
    hashes['var/history_ab_r2/sha256.json']=hashlib.sha256((out/'sha256.json').read_bytes()).hexdigest()
    (d/'evidence.json').write_text(json.dumps(hashes,indent=2)+'\n')
if __name__=='__main__':build()
