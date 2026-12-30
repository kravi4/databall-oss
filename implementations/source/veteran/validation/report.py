"""Standalone offline comparison viewer. Only aggregate results leave the case store."""

import json
import pandas as pd


def report(out):
    frame = pd.read_csv(out / "comparisons.csv")
    anchors = pd.read_csv(out / "leaders.csv")
    content = frame.to_json(orient="records", double_precision=12).replace(
        "<", r"\u003c"
    )
    heads = anchors.to_json(orient="records", double_precision=12).replace(
        "<", r"\u003c"
    )
    vintage = json.loads((out / "registration.json").read_text())["vintage"]
    (out / "index.html").write_text(
        HTML.replace("ROWS_HERE", content)
        .replace("HEADS_HERE", heads)
        .replace("VINTAGE_HERE", vintage[:12])
    )


HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Databall · Forecast validation</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f2;color:#142f36;font:15px/1.45 system-ui}
header{background:#102f38;color:white;padding:32px 5vw} header small{letter-spacing:2px;font-weight:700;color:#80e1c8} h1{font:clamp(33px,5vw,64px)/1.08 Georgia;margin:18px 0 12px}
main{max-width:1550px;margin:0 auto;padding:25px 5vw}p{max-width:850px}header p{color:#d4e6e9}
section{background:white;border-top:3px solid #208273;padding:20px;margin-bottom:22px}
h2{font:27px Georgia;margin:0 0 8px}.row{display:flex;flex-wrap:wrap;gap:18px;margin:16px 0}
input,select,button{font:inherit;border:1px solid #a9bec0;background:white;color:#153740;padding:8px;width:100%;max-width:450px;display:block;border-radius:4px}
button{width:auto;cursor:pointer}label{font-size:13px;font-weight:600}.scroll{overflow:auto;max-height:620px}
table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:10px 12px;border-bottom:1px solid #e8edec;text-align:right}td:first-child,th:first-child{text-align:left}
th{background:#eaf0ee;position:sticky;top:0}tr:hover{background:#f5fbf9}
.good{color:#006453;font-weight:700}.bad{color:#9b4116}small{color:#48616b}
</style>
<header><small>DATABALL &nbsp; / &nbsp; HISTORICAL RESEARCH &nbsp; · &nbsp; VINTAGE VINTAGE_HERE</small>
<h1>Which forecasts held up?</h1>
<p>2014–15 through 2025–26 · Three development seasons and nine evaluation seasons. All historical conclusions remain exploratory. No automatic promotions.</p></header>
<main><section><h2>The incumbent and its closest competition</h2>
<p>Choose a target to see the strongest challenger found in each panel. Selection used these outcomes, so the intervals cannot confirm the selected winner.</p>
<label>Outcome<select id="target"></select></label><div class="scroll"><table id="leaders"></table></div></section>
<section><h2>Compare forecasts</h2>
<div class="row"><label>History and outcomes<select id="panel"><option value="">All panels</option><option>full</option><option>strict</option><option>strict_history</option><option>strict_subset</option></select></label>
<label>Find a model<input id="query" type="search" placeholder="e.g. tracking"></label>
<label>Order by<select id="order"><option value="delta">Change in loss</option><option value="score">Challenger loss</option><option value="p_flip">Annual sign test</option></select></label></div>
<p id="tally"></p><div class="scroll"><table id="grid"></table></div></section>
<p>Lower loss is better. The change subtracts the reference from the challenger. Intervals use 10,000 paired season resamples. Annual tests use equal seasons and exhaustive sign flips. Holm covers the pooled family of reported comparisons. A difference between strict and full history is a sensitivity check on overlapping data.</p>
<p>Strict history changes prior inputs. Strict subset also changes team targets. Other strict panels follow their original study definitions. Check sample sizes, loss units and weight type before comparing rows. The shot-game panel uses nine aggregate annual errors weighted by team sides.</p>
<small>Source tables include comparisons.csv, folds.csv, exposure.csv, blocked.csv, aliases.csv and spatial.csv. Spatial checks use games from a single season and stay separate.</small></main>
<script>
const rows=ROWS_HERE,heads=HEADS_HERE,$=id=>document.getElementById(id);
function table(id,cols,items){
 const t=$(id);t.replaceChildren();const h=t.createTHead().insertRow();
 for(const k of cols){const a=document.createElement("th");a.textContent=k.replaceAll("_"," ");h.append(a)}
 const body=t.createTBody();
 for(const item of items){const r=body.insertRow();for(const k of cols){const x=item[k],cell=r.insertCell();
 cell.textContent=typeof x==='number'&&!['n','seasons','years_better'].includes(k)?x.toFixed(5):x;
 if(k==='delta')cell.className=x<0?'good':'bad'}}
}
for(const key of [...new Set(heads.map(d=>d.target))].sort())$('target').add(new Option(key.replaceAll('_',' '),key));
$('target').value='net_rating';
function render(){
 const name=$('target').value,panel=$('panel').value,q=$('query').value.toLowerCase(),field=$('order').value;
 table('leaders',['panel','reference','base','best_challenger','score','delta','low','high','n','seasons'],heads.filter(d=>d.target===name));
 const items=rows.filter(d=>d.target===name&&(!panel||d.panel===panel)&&d.model.toLowerCase().includes(q)).sort((a,b)=>a[field]-b[field]);
 $('tally').textContent=items.length+' matching rows · '+rows.length+' total comparisons';
 table('grid',['model','panel','loss','weight','reference','base','score','delta','low','high','n','years_better','seasons','p_flip','holm'],items);
}
for(const id of ['target','panel','query','order'])$(id).oninput=render;render();
</script></html>"""
