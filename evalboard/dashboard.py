"""Build a standalone HTML model evaluation dashboard with Plotly charts."""
from __future__ import annotations
import html
import json
from .models import MODEL_SPECS


def build_html(payload: dict, analysis_html: str, plotly_js: str | None = None) -> str:
    """Return one HTML page containing all metrics and visualization data."""
    if plotly_js is None:
        from plotly.offline import get_plotlyjs
        plotly_js = get_plotlyjs()
    encoded = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    models = payload["models"]
    confusion = "".join(f'<div id="cm-{m["key"]}" class="chart"></div>' for m in models)
    html_page = ("""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fraud Detection Model Evaluation</title><style>/*STYLE*/</style></head><body>
<header><h1>Fraud Detection — Model Evaluation Dashboard</h1>
<p>Class imbalance, threshold decisions and model trade-offs on chronological test data.</p></header>
<main><section><h2>Dataset</h2><div id="dataset"></div></section>
<section><h2>Operating threshold and cost assumptions</h2>
<div class="controls"><label>Selection policy <select id="policy"><option value="min_cost">Min cost (validation)</option><option value="max_f1">Max F1 (validation)</option><option value="recall_target">Target recall (validation)</option><option value="default">Threshold 0.5</option></select></label>
<label>Review cost ($) <input id="review" type="number" value="5" min="0"></label>
<label>False alarm friction ($) <input id="friction" type="number" value="10" min="0"></label>
</div><p>Each model's threshold is selected on validation data. Test labels are not used for selection.</p></section>
<section><h2>Metrics comparison</h2><div class="scroll"><table id="metrics-table"></table></div></section>
<section><h2>Confusion matrices</h2><div class="grid">/*CM_DIVS*/</div></section>
<section class="grid"><div><h2>ROC curves</h2><div id="roc" class="chart"></div></div>
<div><h2>Precision-recall curves</h2><div id="pr" class="chart"></div></div></section>
<section><h2>Analysis</h2>/*ANALYSIS*/</section></main>
<script id="payload" type="application/json">/*PAYLOAD*/</script>
<script>/*PLOTLY*/</script><script>/*APP*/</script></body></html>""")
    style = """body{font:15px/1.5 system-ui;background:#f5f7fa;color:#152537;margin:0}header,main{max-width:1180px;margin:auto;padding:22px}header h1{margin-bottom:4px}
section{background:white;margin:16px 0;padding:22px;border:1px solid #dce3eb;border-radius:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}.controls{display:flex;flex-wrap:wrap;gap:18px}
label{display:grid;gap:5px}select,input{padding:9px;border:1px solid #b2c0cb;border-radius:6px}
.chart{height:360px;width:100%}.scroll{overflow:auto}table{width:100%;border-collapse:collapse}
th,td{padding:10px;text-align:right;border-bottom:1px solid #dce3eb}th:first-child,td:first-child{text-align:left}
th{background:#eff4f8}p{color:#4b6173}"""
    app = r"""
const payload=JSON.parse(document.getElementById('payload').textContent);
const $=id=>document.getElementById(id);
const fmt=(x,d=3)=>Number(x).toFixed(d);
function op(m){const k=$('policy').value;const counts=m.test;const thresholds=m.thr;
 let i;if(k==='default'){i=thresholds.indexOf(0.5)}
 else if(k==='max_f1'){const v=m.val;i=v.tp.reduce((best,_,j)=>{const f=j=>2*v.tp[j]/Math.max(1,2*v.tp[j]+v.fp[j]+v.fn[j]);return f(j)>=f(best)?j:best},0)}
 else if(k==='recall_target'){i=0;for(let j=0;j<thresholds.length;j++)if(m.val.tp[j]/Math.max(1,m.val.n_pos)>=payload.recallTarget)i=j;}
 else {let best=Infinity;i=0;for(let j=0;j<thresholds.length;j++){const v=m.val;const cost=(v.tp[j]+v.fp[j])*Number($('review').value)+v.fp[j]*Number($('friction').value)+v.fn_amount[j];if(cost<=best){best=cost;i=j}}}
 const tp=counts.tp[i],fp=counts.fp[i],fn=counts.fn[i],tn=counts.n_neg-fp;
 const precision=tp/Math.max(1,tp+fp),recall=tp/Math.max(1,tp+fn);
 return {tp,fp,tn,fn,precision,recall,f1:2*precision*recall/Math.max(.00001,precision+recall),thr:thresholds[i]};
}
function render(){
 const ds=payload.dataset;
 $('dataset').textContent=ds.rows.toLocaleString()+' transactions; '+ds.frauds+' frauds ('+(100*ds.fraud_rate).toFixed(2)+'%). Chronological train/validation/test split.';
 const rows=payload.models.map(m=>{const c=op(m);return '<tr><td>'+m.name+'</td><td>'+fmt(m.rocAuc)+'</td><td>'+fmt(m.prAuc)+'</td><td>'+fmt(c.thr,4)+'</td><td>'+fmt(c.precision)+'</td><td>'+fmt(c.recall)+'</td><td>'+fmt(c.f1)+'</td><td>'+c.fp+'</td><td>'+c.fn+'</td></tr>'});
 $('metrics-table').innerHTML='<thead><tr>'+['Model','ROC-AUC','PR-AUC','Threshold','Precision','Recall','F1','False positives','False negatives'].map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody>';
 const layout={margin:{l:50,r:10,t:40,b:45},paper_bgcolor:'transparent',plot_bgcolor:'transparent'};
 for(const m of payload.models){const c=op(m);Plotly.react('cm-'+m.key,[{z:[[c.tn,c.fp],[c.fn,c.tp]],x:['Normal','Fraud'],y:['Normal','Fraud'],type:'heatmap',colorscale:'Blues',showscale:false,text:[[c.tn,c.fp],[c.fn,c.tp]],texttemplate:'%{text}'}],{...layout,title:m.name,xaxis:{title:'Predicted'},yaxis:{title:'Actual',autorange:'reversed'}},{responsive:true})}
 Plotly.react('roc',payload.models.map(m=>({x:m.roc.fpr,y:m.roc.tpr,type:'scatter',mode:'lines',name:m.name,line:{color:m.color}})),{...layout,xaxis:{title:'False positive rate'},yaxis:{title:'True positive rate'}},{responsive:true});
 Plotly.react('pr',payload.models.map(m=>({x:m.pr.recall,y:m.pr.precision,type:'scatter',mode:'lines',name:m.name,line:{color:m.color}})),{...layout,xaxis:{title:'Recall'},yaxis:{title:'Precision'}},{responsive:true});
}
['policy','review','friction'].forEach(id=>$(id).addEventListener('change',render));
render();
"""
    for marker,value in {"/*STYLE*/":style,"/*CM_DIVS*/":confusion,"/*ANALYSIS*/":analysis_html,"/*PAYLOAD*/":encoded,"/*PLOTLY*/":plotly_js,"/*APP*/":app}.items():
        html_page=html_page.replace(marker,value)
    return html_page
