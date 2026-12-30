from common import *
import json,html
db=connect();q=db.execute
rows=q(f"""select overall::int,within::int,season,srcname,dstname,metric,comp,tier,round(delta,2),if(testable,round(deltah,2),null),round(deltaf,2),gf::int,id,status from '{out}/search.parquet' where score>0 order by overall""").fetchall()
assert len(rows)==90360
links={}
md=['# BI20 · Verified private leads','All exploratory. Rates per 100 matched possessions. The positive-score browser excludes unsupported and zero-score rows. The full test family stays in search.parquet.']
for f in sorted((out/'verified').glob('*.json')):
 a=json.loads(f.read_text())
 if a.get('status')!='verified':continue
 p=Path(a['report'])
 assert p.exists()
 title=p.read_text().splitlines()[0][2:]
 links[a['rank']]=str(p.relative_to(out))
 md.append(f"- [{title}]({p}) · {a['direct']} direct credits · rank {a['rank']}")
assert len(links)==10
Path('reports.md').write_text('\n\n'.join(md))
page="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Databall · Relationship explorer</title><style>
*{box-sizing:border-box}body{margin:0 auto;padding:4vw;max-width:1450px;background:#fcfaf4;color:#172e39;font:16px/1.45 system-ui}header{display:flex;justify-content:space-between;letter-spacing:2px;font-size:12px;font-weight:bold;border-bottom:2px solid;padding-bottom:12px}h1{font:clamp(32px,5vw,62px) Georgia;margin:26px 0 8px}p{max-width:860px}input,select,button{padding:11px;border:1px solid #a8b6b7;background:#fff;color:inherit;border-radius:4px;font:inherit}input{width:min(100%,315px)}nav{display:flex;gap:8px;flex-wrap:wrap;margin:20px 0}button{cursor:pointer;color:white;background:#116765}button:disabled{opacity:.5}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:12px 8px;text-align:right;border-bottom:1px solid #ccd6d6;white-space:nowrap}td:nth-child(2),th:nth-child(2),td:nth-child(3),th:nth-child(3){text-align:left}thead{background:#143643;color:white}.plus,a{color:#006658}.minus{color:#aa411d}a{font-weight:bold}small{display:block;color:#50626c}article{overflow:auto}footer{margin-top:26px;font-size:14px}#status{padding:10px 0;font-weight:600}</style>
<header><span>DATABALL / BI20</span><span>PRIVATE · 2015–26</span></header>
<h1>Teammate relationships</h1>
<p>Who gets different shots when a teammate plays? Compare the discovery games with held-out games. Each row shows recipient rates with the source on court minus off court, per 100 matched possessions.</p>
<p><b>No lead passed the league-wide correction.</b> The first 50 included 49 close-two relationships. Choose a mechanism to explore less frequent finishes.</p>
<nav><input id=find aria-label="Search players" placeholder="Search one or both players"><select id=mechanism aria-label=Mechanism><option value="">All mechanisms</option><option value=cut>Cutting attempts</option><option value=dunk>Dunk attempts</option><option value=layup>Assisted layup makes</option><option value=lob>Alley-oops</option><option value=rim>Twos within four feet</option></select>
<select id=year aria-label=Year><option value="">All ending years</option></select><select id=cohort aria-label=Cohort><option value="">All cohorts</option><option value=strict>Strict only</option><option value=sensitivity_only>Sensitivity only</option></select><select id=cases aria-label=Cases><option value="">All leads</option><option value=verified>With evidence report</option><option value=reverse>Sign reversals</option></select></nav>
<div id=status aria-live=polite></div><article><table><thead><tr><th>Rank</th><th>Source → Recipient</th><th>Mechanism</th><th>Year</th><th>Discover</th><th>Held out</th><th>Combined</th><th>Games</th><th>Evidence</th></tr></thead><tbody id=results></tbody></table></article>
<nav><button id=prev>Previous</button><button id=next>Next</button></nav>
<footer>Only positive discovery scores appear. A dash means no supported directional test. Ranks stay fixed under filtering. Close twos, cuts and dunks overlap. Layups count assist-marked makes only. Recorded finishes cannot establish defensive attention. Reports open local Markdown files.</footer>
<script>
const data=DATASET,links=LINKS,el=x=>document.getElementById(x);let offset=0;
for(let i=2026;i>=2015;--i)el('year').add(new Option(i,i))
function draw(){
let [s,m,y,c,f]=['find','mechanism','year','cohort','cases'].map(x=>el(x).value.toLowerCase());
let a=data.filter(r=>(!m||r[5]==m)&&(!y||r[2]==y)&&(!c||r[7]==c)&&(!f||(f=='verified'?links[r[0]]:r[8]*r[9]<0))&&s.split(' ').every(t=>(r[3]+' '+r[4]).toLowerCase().includes(t)));
el('status').textContent=a.length?(offset+1)+'–'+Math.min(offset+30,a.length)+' of '+a.length.toLocaleString()+' leads':'No supported leads for these filters';
el('results').replaceChildren();
for(const r of a.slice(offset,offset+30)){
let tr=el('results').insertRow();function cell(t){let td=tr.insertCell();td.textContent=t;return td}
cell(r[0]);let td=cell(r[3]+' → '+r[4]);td.appendChild(document.createElement('small')).textContent=r[6].replace('_',' ')+' · '+r[7].replace('_',' ');
cell(r[5]+' #'+r[1]);cell(r[2]);for(let v of r.slice(8,11))cell(v===null?'—':(v>0?'+':'')+v.toFixed(2)).className=v===null?'':v>0?'plus':'minus';
cell(r[11]);if(links[r[0]]){let b=cell('').appendChild(document.createElement('a'));b.href=links[r[0]];b.textContent='Report'}else cell('—')}
el('prev').disabled=offset===0;el('next').disabled=offset+30>=a.length}
document.querySelectorAll('input,select').forEach(e=>e.oninput=()=>{offset=0;draw()});el('prev').onclick=()=>{offset-=30;draw()};el('next').onclick=()=>{offset+=30;draw()};draw()
</script></html>"""
(out/'explorer.html').write_text(page.replace('DATASET',json.dumps(rows,separators=(',',':')).replace('<','\\u003c')).replace('LINKS',json.dumps(links)))
print(len(rows),len(links))
