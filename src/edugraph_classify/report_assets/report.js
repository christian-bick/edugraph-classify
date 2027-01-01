"use strict";
const $ = id => document.getElementById(id);
const {run, phases, baseline} = JSON.parse($("report-data").textContent);
const epochs = phases.filter(p => p.epoch !== "final");
const num = n => Number(n).toLocaleString("en-US");
const pct = n => n == null ? "—" : (100 * n).toFixed(2) + "%";
const ratio = (a,b) => b ? a / b : null;
const fraction = (a,b) => num(a) + " / " + num(b);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
const title = s => esc(s.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/^[a-z]/, c=>c.toUpperCase()));
const exact = p => Math.round(p.explicit.n * p.explicit.exact_set_match);
const colors = {exact:"var(--accent)", micro:"var(--teal)", macro:"var(--sky)", fn:"var(--orange)", fp:"var(--lav)"};
const series = [
  ["exact","Exact match",p=>p.explicit.exact_set_match],
  ["micro","Micro F1",p=>p.explicit.f1],
  ["macro","Macro F1",p=>p.label_macro_f1],
];
const visible = new Set(series.map(s=>s[0]));
const paths = {
  overview:"M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  lenses:"M14.5 10a6.5 6.5 0 1 1-13 0 6.5 6.5 0 1 1 13 0 M22.5 14a6.5 6.5 0 1 1-13 0 6.5 6.5 0 1 1 13 0",
  labels:"M3 3h9l9 9-9 9-9-9z M8 8h.1 M9 8a1 1 0 1 1-2 0 1 1 0 1 1 2 0",
  examples:"M3 4h18v16H3z M3 9h18M3 14h18 M9 9v11",
  info:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M12 11v5M12 7.5h.01",
  print:"M6 8V3h12v5M6 17H3V8h18v9h-3M6 14h12v7H6z M17 11h1",
  arrow:"M4 12h15m-6-6 6 6-6 6", next:"m9 6 6 6-6 6", close:"M6 6l12 12M6 18 18 6",
  model:"M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5M12 12v10",
  database:"M3 6c0-5 18-5 18 0S3 11 3 6v12c0 5 18 5 18 0V6M3 12c0 5 18 5 18 0",
  images:"M3 4h18v16H3z M4 17l6-6 4 4 2-2 5 5M16 8.5h.05",
  export:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
};
function icon(key, size=16) {
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[key]}"/></svg>`;
}
const dot = color => `<i class="dot" style="--color:${color}"></i>`;
const link = (action,text,value="") => `<button class="link" data-action="${action}" data-value="${esc(value)}">${text}${icon("arrow",15)}</button>`;
const label = (name,cls="neutral") => `<span class="pill ${cls}">${esc(name)}</span>`;
const group = (name,html) => `<section><h3>${name}</h3>${html}</section>`;
const head = (name,detail="") => `<div class="row section-title"><h2>${name}</h2>${detail}</div>`;
const section = (name,content,action="") => `<section class="card">${head(name,action)}${content}</section>`;
const rows = items => `<dl>${items.filter(([,v])=>v!=null).map(([k,v])=>`<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>`;
function table(headers,body,bands="") {
  return `<div class="scroll"><table><thead>${bands}<tr>${headers.map(h=>`<th scope="col">${h}</th>`).join("")}</tr></thead>
    <tbody>${body||`<tr><td class="blank" colspan="${headers.length}">No results match the filters.</td></tr>`}</tbody></table></div>`;
}
function bar(n,color) {
  return `<div class="track" aria-hidden="true"><i style="width:${100*n}%; --color:${color}"></i></div>`;
}
function rate(n,color=colors.exact) {
  return `<div class="rate">${n==null ? "" : bar(n,color)}<b>${pct(n)}</b></div>`;
}
function metric(name,value,note,delta="") {
  return `<section class="card kpi"><div class="label">${name}</div>
    <div class="value">${value.replace("%",'<span class="pct">%</span>')}</div><div class="inline">${delta}${note}</div></section>`;
}
function change(diff,percent=true) {
  const d = percent ? (diff*100).toFixed(2)+" pp" : num(diff);
  return label((diff>0?"+":"")+d, diff===0?"neutral":(percent?diff>0:diff<0)?"up":"down");
}
const tabs = ["overview", ...(run.schema ? ["lenses"] : []), "labels", "examples"];
let phase = phases.find(p=>p.epoch===run.selected);
let tab = location.hash==="#lenses" && run.schema ? "lenses" : "overview";
let filters, sortKey, descending, page, entries, byLabel;
const pageSize = 15;
function resetFilters() {
  filters = {search:"",lens:"",dimension:"",view:"",outcome:tab==="examples"?"wrong":"",label:"",frequency:""};
  sortKey = tab==="lenses" ? (auditEnabled()?"unlinked_per_linked":"annotated") : "errors";
  descending=true;
  page=0;
}
function go(name, preset={}) {
  tab=name;
  resetFilters();
  Object.assign(filters,preset);
  render();
  window.scrollTo(0,0);
}
function pick(epoch) {
  phase=phases.find(p=>String(p.epoch)===String(epoch));
  go(tab);
}
function render() {
  const final=phase.epoch==="final";
  byLabel=new Map(phase.labels.map(r=>[r.name,r]));
  $("title").textContent=final?"Final assessment":"Validation report";
  $("cohort").textContent=final?"Reserved cohort":run.full?"Full validation":"Sampled validation";
  $("phase").value=phase.epoch;
  $("subtitle").innerHTML=[
    ["model",esc(run.model.split("/").pop())],
    ["database",`Dataset ${esc(run.release)}`],
    ["images",`${num(phase.explicit.n)} images`],
  ].map(([i,v])=>`<span class="inline">${icon(i)}${v}</span>`).join("");
  const badges={lenses:Object.keys((auditEnabled()?phase.audit:phase.lenses)?.per_lens||{}).length,labels:phase.labels.length,examples:phase.cases.length};
  $("nav").innerHTML=tabs.map(t=>`<button data-action="tab" data-value="${t}" ${tab===t?'aria-current="page"':""}>
      ${icon(t,17)}${title(t)}${t!=="overview"?`<span class="num">${num(badges[t])}</span>`:""}</button>`).join("");
  $("notes").innerHTML=`<b>${final?"Reserved assessment":"Selection validation"}</b> · ${final?
    "Only the selected checkpoint was evaluated on this separate cohort.":
    "These images guided checkpoint selection by exact set match, then micro F1."}
    Counts refer to images. Task independence is unverified.<br>${run.schema===1?
    "Historical gold-active supervision · Saved metrics only. Unannotated families were not assessed.":
    run.schema===2?"Released per-image supervision · Inactive lens predictions are excluded from scored metrics.":
    "All explicit labels are assessed. Duplicate or malformed outputs fail exact match."}`;
  if (tab==="overview") {
    $("panel").innerHTML=overview(final);
    if (!final) drawPlot();
  } else {
    $("panel").innerHTML=tab==="lenses"?(auditEnabled()?auditPanel():lenses()):explorer();
    refresh();
  }
}

function overview(final) {
  const m=phase.explicit, previous=final?null:epochs[epochs.indexOf(phase)-1];
  const errors=m.n-exact(phase);
  const delta=(key)=>previous?change(key(phase)-key(previous)):"";
  const cards=[
    metric("Exact set match",pct(m.exact_set_match),fraction(exact(phase),m.n)+" images",delta(series[0][2])),
    metric("Micro F1",pct(m.f1),"Across labels",delta(series[1][2])),
    metric("Macro F1",pct(phase.label_macro_f1),"Mean per label",delta(series[2][2])),
    metric("Images with errors",num(errors),link("wrong","Inspect errors"),previous?change(errors-(previous.explicit.n-exact(previous)),false):""),
  ].join("");
  const correction=previous ? `<div class="panel-foot row"><span>vs. epoch ${previous.epoch} · pp = percentage points</span>
      <span class="inline">${["recovered","regressed"].map(k=>`<button class="pill ${k==="recovered"?"up":"down"}" data-action="cases" data-value="${k}">${num(phase.cases.filter(c=>c.change===k).length)} ${k}${icon("next",13)}</button>`).join("")}</span></div>` :
      '<div class="panel-foot">Select a point to inspect that checkpoint.</div>';
  const chart=`<section class="card chart-card">${head("Validation by epoch",
      `<span class="legend">${series.map(([key,name])=>`<button data-action="series" data-value="${key}" aria-pressed="${visible.has(key)}">${dot(colors[key])}${name}</button>`).join("")}</span>`)}
      <div id="chart" class="plot"></div>${correction}</section>`;
  const dimension=Object.entries(phase.per_dimension).sort((a,b)=>(b[1].fn+b[1].fp)-(a[1].fn+a[1].fp));
  const max=Math.max(1,...dimension.map(([,d])=>d.fn+d.fp));
  const breakdown=`<section class="card chart-card">${head("Label errors by dimension")}
      <div class="legend"><span>${dot(colors.fn)} Missing · ${num(m.fn)}</span><span>${dot(colors.fp)} Extra · ${num(m.fp)}</span></div>
      <div class="error-bars">${dimension.map(([k,d])=>`<button data-action="dimension" data-value="${esc(k)}">
        <span class="row"><b>${title(k)}</b><span><span class="small">${num(d.fn)} missing · ${num(d.fp)} extra</span>
          <span class="divider">/</span><span class="dim-qty">${num(d.fn+d.fp)}</span></span></span>
        <span class="track"><i style="width:${100*d.fn/max}%; --color:${colors.fn}"></i><i style="width:${100*d.fp/max}%; --color:${colors.fp}"></i></span>
      </button>`).join("")}</div>
      <div class="panel-foot row"><span><strong>${num(m.fn+m.fp)}</strong> total label errors</span>${link("tab","Explore labels","labels")}</div></section>`;
  const scores = section("Scoring summary",table(["Scoring rule","Exact match","Precision","Recall","Micro F1"],
    [["Assessed",m],["Canonical",phase.canonical],["Unmasked",phase.unmasked?.explicit],["Unmasked canonical",phase.unmasked?.canonical]]
    .filter(([,v])=>v).map(([k,d])=>`<tr><td>${k}</td><td>${pct(d.exact_set_match)}</td><td>${pct(d.precision)}</td>
      <td>${pct(d.recall)}</td><td>${pct(d.f1)}</td></tr>`).join(""))+
    `<p class="sub">Raw invalid outputs · ${pct(phase.invalid_output_rate)}${phase.scored_invalid_output_rate!=null?
      " &nbsp;·&nbsp; Assessed invalid · "+pct(phase.scored_invalid_output_rate):""}</p>`);
  return `<div class="cards">${cards}</div>${auditSummary()}<div class="plots">${final?scores:chart}${breakdown}</div>
    ${slices()}<div class="pair">${final?"":scores}${section("Inference profile",rows([
      ["Median latency",milliseconds(phase.latency_seconds.median)],["p95 latency",milliseconds(phase.latency_seconds.p95)],
      ["Prompt tokens",num(phase.usage.prompt_tokens)],["Generated tokens",num(phase.usage.completion_tokens)]])+
      '<p class="sub">Per-image prediction time, including preprocessing and decoding. Excludes model loading and report generation.</p>')}</div>`;
}
function milliseconds(t) { return t==null?"—":num(Math.round(t*1000))+" ms"; }
function slices() {
  const {per_view,per_dimension,training_frequency_slices:freq}=phase;
  const slice=(name,v,action,key)=>`<tr><td>${link(action,name,key)}</td><td>${num(v.tp+v.fn)}</td>
    <td>${num(v.fn)}</td><td>${num(v.fp)}</td><td>${pct(ratio(v.tp,v.tp+v.fp))}</td>
    <td>${pct(ratio(v.tp,v.tp+v.fn))}</td><td>${rate(ratio(2*v.tp,2*v.tp+v.fp+v.fn),colors.micro)}</td></tr>`;
  const headers=["Dimension","Gold labels","Missing","Extra","Precision","Recall","Micro F1"];
  return section("Performance by view",table(["Image view","Correct images","Missing","Extra","Precision","Recall","Exact match"],
    Object.entries(per_view).map(([k,v])=>`<tr><td>${link("view",title(k),k)}</td><td>${fraction(Math.round(v.n*v.exact_set_match),v.n)}</td>
      <td>${num(v.fn)}</td><td>${num(v.fp)}</td><td>${pct(ratio(v.tp,v.tp+v.fp))}</td>
      <td>${pct(ratio(v.tp,v.tp+v.fn))}</td><td>${rate(v.exact_set_match)}</td></tr>`).join("")))+
    section("Dimensions and training frequency",table(headers,Object.entries(per_dimension).map(([k,v])=>slice(title(k),v,"dimension",k)).join(""))+
    table(["Training occurrences",...headers.slice(1)],[["unseen","Unseen"],["rare_1_4","Rare · 1–4"],["common_5_plus","Common · 5+"]]
      .map(([k,name])=>slice(name,freq[k],"frequency",k)).join(""))+
    '<p class="sub">Frequency groups count explicit labels. An image can contribute to multiple groups. A dash means no denominator.</p>');
}

function drawPlot() {
  const box=$("chart");
  if (!box || box.clientWidth<10) return;
  const w=box.clientWidth, h=211, left=54, right=w-26, top=21, bottom=h-29;
  const points=baseline?[baseline,...epochs]:epochs;
  const x=i=>points.length===1 ? (left+right)/2 : left+i*(right-left)/(points.length-1);
  const y=v=>bottom-v*(bottom-top);
  const name=p=>p===baseline?"Baseline":"Epoch "+p.epoch;
  const grid=[0,.25,.5,.75,1].map(n=>`<path d="M${left},${y(n)}H${right}" stroke="var(--line)" stroke-dasharray="3 4"/>
    <text x="${left-24}" y="${y(n)+4}" text-anchor="end">${n*100}%</text>`).join("");
  const shown=series.filter(([key])=>visible.has(key));
  const paths=shown.map(([key,,fn])=>{
    const d=points.map((p,i)=>(i?"L":"M")+x(i)+" "+y(fn(p))).join(" ");
    return (key==="exact"?`<path d="${d} L${x(points.length-1)} ${bottom} L${x(0)} ${bottom} Z" fill="url(#shade)"/>`:"")+
      `<path d="${d}" fill="none" stroke="${colors[key]}" stroke-width="2.6" stroke-linejoin="round" ${key==="macro"?'stroke-dasharray="6 4"':""}/>
       ${points.map((p,i)=>`<circle cx="${x(i)}" cy="${y(fn(p))}" r="${p===phase?5:3.9}" fill="${colors[key]}" stroke="white" stroke-width="1.8"/>`).join("")}`;
  }).join("");
  const stride=Math.max(1,Math.ceil(points.length*64/(w-20)));
  const at=points.indexOf(phase);
  const ticks=points.map((p,i)=>{
    const l=i? (x(i-1)+x(i))/2:left-10, r=i+1<points.length?(x(i)+x(i+1))/2:right+14;
    const label=name(p), show=(i%stride===0 || i===at) && (i===at||Math.abs(i-at)>=stride);
    const value=p.explicit.exact_set_match;
    const close=shown.some(([k,,fn])=>k!=="exact"&&Math.abs(fn(p)-value)<.15 && fn(p)>=value);
    const ly=y(value)+((close||value>.9)&&value>.15?20:-12);
    const tip=[label,...shown.map(([,n,fn])=>n+" "+pct(fn(p)))].join(", ");
    return (show?`<text x="${x(i)}" y="${h-6}" text-anchor="middle" style="${p===phase?"fill:var(--accent);font-weight:650":""}">${label}</text>`+
      (visible.has("exact")?`<text class="point-label" x="${x(i)}" y="${ly}" text-anchor="middle">${(value*100).toFixed(1)}%</text>`:""):"")+
      `<rect x="${l}" y="0" width="${r-l}" height="${h}" fill="transparent" data-point="${i}" aria-label="${tip}"
      ${p===baseline?'role="img"':'class="hit" tabindex="0" role="button" data-action="pick" data-value="'+p.epoch+'"'}></rect>`;
  }).join("");
  box.innerHTML=`<svg viewBox="0 0 ${w} ${h}" role="group" aria-label="Validation metrics by epoch">
    <defs><linearGradient id="shade" x2="0" y2="1"><stop stop-color="var(--accent)" stop-opacity=".14"/>
    <stop offset="1" stop-color="var(--accent)" stop-opacity=".015"/></linearGradient></defs>
    ${grid}<path d="M${x(at)} ${top} V${bottom}" stroke="var(--accent)" stroke-opacity=".5" stroke-dasharray="3 3"/>
    ${paths}${ticks}</svg><div class="plot-tip" hidden></div>`;
  const tip=box.querySelector(".plot-tip");
  box.querySelectorAll("[data-point]").forEach(node=>{
    const i=Number(node.dataset.point), p=points[i];
    function show(){
      tip.style.left=(x(i)+180>w?Math.max(0,x(i)-176):x(i)+12)+"px";
      tip.innerHTML="<b>"+name(p)+(p.epoch===run.selected?" · Selected":"")+"</b>"+
        shown.map(([,n,f])=>`<div class="row"><span>${n}</span>${pct(f(p))}</div>`).join("");
      tip.hidden=false;
    }
    node.onmouseenter=show; node.onfocus=show;
    node.onmouseleave=node.onblur=()=>tip.hidden=true;
    node.onkeydown=e=>{ if (e.key==="Enter"||e.key===" ") {e.preventDefault();pick(p.epoch);} };
  });
}
function lenses() {
  const {active_empty:e,annotated:a,inactive:i}=phase.lenses.overall;
  const cards=[
    metric("Annotated recall",pct(a.recall),fraction(a.true_positives,a.gold_labels)+" gold labels found"),
    metric("Predicted with no reference label",pct(e.prediction_rate),e.decisions?fraction(e.with_predictions,e.decisions)+" decisions · "+num(e.false_positive_labels)+" false positives":"No active-empty decisions"),
    metric("Inactive prediction rate",pct(i.prediction_rate),fraction(i.with_predictions,i.decisions)+" decisions · "+num(i.unassessed_labels)+" unassessed labels"),
  ].join("");
  const note=run.schema===1?"Historical gold-active masks record no active-empty families. A dash means the rate cannot be estimated.":
    "The reference has no labels for a lens marked active and empty.";
  return `<div class="cards three">${cards}</div><div class="side-note">${note} No matching rule evidence is available to separate unscored predictions for review.</div>
    <section class="card">${head("Lens families",downloadButton())}
      <p class="sub">A decision is one image and one family. Recall counts individual gold labels. Select a family to inspect its labels and examples.</p>
      <div id="results"></div></section>`;
}
function lensRows(){
  const familyRows=Object.entries(phase.lenses.per_lens).map(([name,d])=>{
    const {annotated:a,inactive:i,active_empty:e}=d;
    return {name,annotated:a.decisions,found:a.true_positives,gold:a.gold_labels,recall:a.recall,
      empty:e.decisions,empty_hits:e.with_predictions,empty_rate:e.prediction_rate,empty_fp:e.false_positive_labels,
      inactive:i.decisions,inactive_hits:i.with_predictions,inactive_rate:i.prediction_rate,unassessed:i.unassessed_labels};
  });
  entries=sortRows(familyRows);
  const cell=(n,a,b,color)=>`<td>${rate(n,color)}<div class="counts">${fraction(a,b)}</div></td>`;
  return table(sortHeaders([["Lens","name"],["Annotated images","annotated"],["Recall","recall"],["Active-empty hits","empty_rate"],
      ["False Positives¹","empty_fp"],["Inactive hits","inactive_rate"],["Unassessed labels","unassessed"]]),
    entries.map(r=>`<tr data-action="lens" data-value="${esc(r.name)}"><td>${link("lens",title(r.name),r.name)}</td>
      <td>${num(r.annotated)}</td>${cell(r.recall,r.found,r.gold,colors.micro)}
      ${cell(r.empty_rate,r.empty_hits,r.empty,colors.fn)}<td>${num(r.empty_fp)}</td>
      ${cell(r.inactive_rate,r.inactive_hits,r.inactive,"var(--subtle)")}<td>${num(r.unassessed)}</td></tr>`).join(""))+
      '<p class="sub">Hits count images with at least one prediction in the family. ¹ Counts only extra labels on active-empty images.</p>';
}
function lensHistory(name){
  if(phase.epoch==="final"||epochs.length<2) return "";
  const trend=epochs.map(p=>{
    const {annotated:a,active_empty:e,inactive:i}=p.lenses.per_lens[name];
    return `<tr><td>${p===phase?"● ":""}${p.epoch}</td><td>${pct(a.recall)}</td><td>${pct(e.prediction_rate)}</td>
      <td>${num(e.false_positive_labels)}</td><td>${pct(i.prediction_rate)}</td></tr>`;
  }).join("");
  return group("Validation by epoch",table(["Epoch","Recall","Empty hits","Empty extras","Inactive hits"],trend));
}
function lensViews(name){
  const result=["Question","Solution"].map((view,i)=>{
    const family=label=>byLabel.get(label)?.lens===name;
    const cases=phase.cases.filter(c=>c.solution===Boolean(i));
    const active=cases.filter(c=>c.active.includes(name));
    const empty=active.filter(c=>!c.gold.some(family));
    const inactive=cases.length-active.length;
    const count=(rows,field)=>rows.reduce((total,row)=>total+row[field].filter(family).length,0);
    const total=count(active,"gold"), missed=count(active,"missed");
    const hits=empty.filter(c=>c.extra.some(family)).length;
    const unassessed=cases.filter(c=>c.ignored.some(family)).length;
    return `<tr><td>${link("lens-view",view,view.toLowerCase())}</td>
      <td>${fraction(total-missed,total)}</td><td>${fraction(hits,empty.length)}</td>
      <td>${fraction(unassessed,inactive)}</td></tr>`;
  }).join("");
  return group("Evidence by view",table(["View","Found / gold","Empty hits","Inactive hits"],result));
}
function showLens(name){
  const {annotated:a,active_empty:e,inactive:i}=phase.lenses.per_lens[name];
  const labels=phase.labels.filter(r=>r.lens===name);
  const action=(key,n,text)=>n?link("lens-cases",text+" · "+num(n),key):"—";
  openModal(title(name),`<p class="sub">${esc(name)} · ${num(a.decisions+e.decisions)} active images · ${num(i.decisions)} inactive images</p>`+
    group("Annotated",`<p class="sub">${fraction(a.true_positives,a.gold_labels)} gold labels recovered · ${pct(a.recall)} recall</p>`+
      action("annotated",a.decisions,"Inspect annotated images"))+
    group("Active and empty",`<p class="sub">${num(e.false_positive_labels)} extra labels across ${num(e.decisions)} decisions</p>`+
      action("emptyHits",e.with_predictions,"Inspect false positives"))+
    group("Inactive",`<p class="sub">${num(i.unassessed_labels)} unassessed labels across ${num(i.decisions)} decisions</p>`+
      action("inactiveHits",i.with_predictions,"Inspect inactive emissions"))+
    lensViews(name)+lensHistory(name)+
    group("Labels in these predictions or gold sets",`<div class="taglist">${labels.map(r=>chip(r.name,"neutral")).join("")||"None"}</div>`)+
    link("lens-labels","Explore family labels",name));
  $("dialog").dataset.lens=name;
}
function select(key,name,options){
  return `<select aria-label="${name}" data-filter="${key}">${options.map(([k,v])=>`<option value="${esc(k)}" ${filters[key]===k?"selected":""}>${esc(v)}</option>`).join("")}</select>`;
}
const lensKeys=()=>Object.keys(phase.lenses?.per_lens||{});
function downloadButton(){
  return `<button class="plain" data-action="csv">${icon("export")}Export CSV</button>`;
}
function explorer(){
  const labels=tab==="labels";
  const tools=labels?select("dimension","Dimension",[["","All dimensions"],["areas","Areas"],["scopes","Scopes"],["abilities","Abilities"]])+
    select("frequency","Training frequency",[["","All frequencies"],["unseen","Unseen"],["rare_1_4","Rare · 1–4"],["common_5_plus","Common · 5+"]]):
    select("view","Image view",[["","Both views"],["question","Questions"],["solution","Solutions"]]);
  const outcomes=[["wrong","With errors"],["","All outcomes"],["exact","Exact matches"],["missed","Missing labels"],["extra","Extra labels"],
    ["invalid","Raw invalid"]];
  if(epochs.indexOf(phase)>0) outcomes.push(["recovered","Recovered"],["regressed","Regressed"]);
  if(phase.lenses) {
    outcomes.push(["ignored","Unassessed emissions"]);
    if(auditEnabled()) for(const k of ["outside","backed","rejected","omitted","found","surplus"]) outcomes.push([k,auditHeading(k)+" · lenses"]);
    if(filters.lens) outcomes.push(["annotated","Annotated"],["empty","Active and empty"],["emptyHits","Empty reference"],["inactiveHits","Unscored predictions"]);
  }
  const auditing=auditOutcome(filters.outcome);
  const keys=auditing?Object.keys(phase.audit.per_lens):lensKeys();
  const lens=phase.lenses ? select("lens","Lens family",[["","All lenses"],...keys.map(k=>[k,k.replace(/([a-z])([A-Z])/g,"$1 $2")]),...(labels?[["_none","Unlensed"]]:[])]) : "";
  const search=`<input data-filter="search" type="search" value="${esc(filters.search)}" aria-label="Search" placeholder="${labels?"Search labels":"Search IDs or labels"}">`;
  const extra=filters.label?`<button class="pill" data-action="clear-label">${esc(filters.label)} ${icon("close",14)}</button>`:"";
  const previous=epochs[epochs.indexOf(phase)-1];
  const note=auditing?auditCohort()+". Image status refers to the original scores. "+link("audit-open","Return to lenses"):
    labels?"Labels appearing in gold or predictions. Select a label to inspect its images."+
      (phase.lenses?" Assessed shows the share of predictions included in precision.":""):
    "Select an image to review its gold labels and predictions."+
    (filters.lens?" Lens filters include active images and inactive emissions. Exact match always refers to the whole image.":"")+
    (previous?" Changes compare with epoch "+previous.epoch+".":"");
  return `<section class="card">${head(labels?"Label performance":"Example review",downloadButton())}
    <p class="sub">${note}</p><div class="toolbar" style="margin-top:16px"><div class="filters">${search}${tools}${lens}
    ${labels?"":select("outcome","Outcome",outcomes)}${extra}</div><button class="link" data-action="reset">Reset filters</button></div>
    <div id="results"></div></section>`;
}

function sortHeaders(fields) {
  return fields.map(([name,key])=>`<button data-action="sort" data-value="${key}">${name} ${sortKey===key?(descending?"↓":"↑"):"↕"}</button>`);
}
function sortRows(items,value=(row,key)=>row[key]) {
  return items.sort((a,b)=>{
    const x=value(a,sortKey), y=value(b,sortKey);
    if (x==null||y==null) return Number(x==null)-Number(y==null);
    if(sortKey==="unlinked_per_linked" && x===y) return b.outside-a.outside||a.name.localeCompare(b.name,"en");
    const order=typeof x==="string"?x.localeCompare(y,"en"):x-y;
    return (descending?-1:1)*order||a.name.localeCompare(b.name,"en");
  });
}
function contains(value) {return value.toLowerCase().includes(filters.search.trim().toLowerCase());}
function labelRows(){
  const rows=phase.labels.filter(r=>
    (!filters.lens || (r.lens||"_none")===filters.lens) && (!filters.dimension || r.dimension===filters.dimension) &&
    (!filters.frequency || (r.train===0?"unseen":r.train<5?"rare_1_4":"common_5_plus")===filters.frequency) && contains(r.name));
  entries=sortRows(rows.map(r=>({...r,support:r.tp+r.fn,errors:r.fp+r.fn,precision:ratio(r.tp,r.tp+r.fp),
    predictions:r.tp+r.fp+r.ignored,assessed:ratio(r.tp+r.fp,r.tp+r.fp+r.ignored),
    recall:ratio(r.tp,r.tp+r.fn),f1:ratio(2*r.tp,2*r.tp+r.fp+r.fn)})));
  const headers=[["Label","name"],["Train","train"],["Support","support"],["Missing","fn"],["Extra","fp"],["Errors","errors"],
    ["Precision","precision"],["Recall","recall"],["F1","f1"]];
  if(phase.lenses) headers.splice(3,0,["Predicted","predictions"],["Assessed","assessed"],["Unassessed","ignored"]);
  return table(sortHeaders(headers),slicePage().map(r=>`<tr data-action="label" data-value="${esc(r.name)}">
    <td><button class="link" data-action="label" data-value="${esc(r.name)}">${esc(r.name)}</button>
      <div class="counts">${title(r.dimension)}${r.lens?" · "+title(r.lens):""}</div></td>
    <td>${num(r.train)}</td><td>${num(r.support)}</td>${phase.lenses?`<td>${num(r.predictions)}</td>
    <td class="${r.ignored?"amber":""}">${pct(r.assessed)}</td><td>${num(r.ignored)}</td>`:""}
    <td>${num(r.fn)}</td><td>${num(r.fp)}</td><td><strong>${num(r.errors)}</strong></td>
    <td>${pct(r.precision)}</td><td>${pct(r.recall)}</td><td>${pct(r.f1)}</td></tr>`).join(""))+
    pager("labels")+'<p class="sub">A dash means no denominator.'+
    (phase.lenses?" Unassessed labels are excluded from precision and recall.":"")+'</p>';
}
function auditLabels(c){
  return (c.audit?.[filters.outcome]||[]).filter(n=>
    (!filters.lens||run.audit.members[n]===filters.lens)&&(!filters.label||filters.label===n));
}
function matches(c){
  const {lens,view,outcome,label}=filters;
  const inFamily=name=>byLabel.get(name)?.lens===lens;
  const selected=name=>(!lens||inFamily(name))&&(!label||name===label);
  const gold=c.gold.some(selected), over=c.extra.some(selected), under=c.missed.some(selected), inactive=c.ignored.some(selected);
  const active=c.active.includes(lens);
  if(view && c.solution!==(view==="solution")) return false;
  if(auditOutcome(outcome)) return auditLabels(c).length>0 &&
    (!filters.search || [c.id,...auditLabels(c),...(c.audit.gold||c.gold)].some(contains));
  if(label && !(gold||over||inactive)) return false;
  if(lens && !(active||inactive)) return false;
  if(filters.search && ![c.id,...c.gold,...c.extra,...c.ignored].some(contains)) return false;
  switch(outcome) {
    case "wrong": return lens||label?under||over:!c.exact;
    case "exact": return c.exact;
    case "missed": return under;
    case "extra": return over;
    case "invalid": return !c.raw_valid;
    case "recovered": case "regressed": return c.change===outcome;
    case "ignored": case "inactiveHits": return inactive;
    case "annotated": return active&&c.gold.some(inFamily);
    case "empty": return active&&!c.gold.some(inFamily);
    case "emptyHits": return active&&!c.gold.some(inFamily)&&over;
    default: return true;
  }
}
function status(c) {
  return `<div class="inline">${label(c.solution?"Solution":"Question")}${label(c.exact?"Exact":c.valid?"Error":"Invalid",c.exact?"correct":"down")}
    ${["regressed","recovered"].includes(c.change)?label(title(c.change),c.exact?"up":"missed"):""}</div>`;
}
function sampleTags(names,style){
  return names.length?`<div class="taglist"><span class="chip ${style}">${esc(names[0])}</span>${names.length>1?label("+"+(names.length-1)):""}</div>`:"—";
}
function exampleRows(){
  entries=phase.cases.filter(matches);
  const auditing=auditOutcome(filters.outcome);
  const result=slicePage().map((c,i)=>`<button class="case" data-action="example" data-value="${page*pageSize+i}">
    <div>${status(c)}<div class="path">${esc(c.id.split("/").pop())}</div></div>
    ${auditing?`<div><span class="small">${auditHeading(filters.outcome)}</span>
      ${sampleTags(auditLabels(c),{backed:"ignored",outside:"missed",rejected:"neutral",surplus:"neutral",omitted:"neutral",found:"correct"}[filters.outcome])}</div>
      <div><span class="small">Reference labels</span>${c.audit.changed?"Revised":"Unchanged"}</div>`:
      `<div><span class="small">Missing</span>${sampleTags(c.missed,"missed")}</div>
      <div><span class="small">Extra</span>${sampleTags(c.extra,"extra")}</div>`}${icon("next")}</button>`).join("");
  return `<div class="row section-title"><strong>${num(entries.length)} images</strong>
    <span class="small">${auditing?num(entries.reduce((n,c)=>n+auditLabels(c).length,0))+" matching labels · ":""}${num(entries.filter(c=>c.exact).length)} exact matches · ${num(entries.filter(c=>!c.exact).length)} with errors</span></div>
    <div class="case-list">${result||'<p class="blank">No images match the filters.</p>'}</div>`+pager("images");
}
function chip(v,style) {return `<button class="chip ${style}" data-action="label" data-value="${esc(v)}">${esc(v)}</button>`;}
function showExample(index) {
  const c=entries[index], correct=c.gold.filter(x=>!c.missed.includes(x));
  const tags=(name,labels,style)=>group(name+" · "+num(labels.length),
    `<div class="taglist">${labels.map(v=>chip(v,style)).join("")||"—"}</div>`);
  const prior=epochs[epochs.indexOf(phase)-1]?.cases.find(p=>p.id===c.id);
  const changes=prior?`<details><summary>Epoch ${epochs[epochs.indexOf(phase)-1].epoch} · ${prior.exact?"Exact match":"With errors"}</summary>
    ${tags("Missing",prior.missed,"missed")}${tags("Extra",prior.extra,"extra")}</details>`:"";
  const family=phase.lenses?group("Active lenses",`<div class="taglist">${c.active.map(l=>`<button class="chip" data-action="lens" data-value="${esc(l)}">${title(l)}</button>`).join("")||"None"}</div>`)+
    tags("Unassessed predictions",c.ignored,"ignored"):"";
  const url=run.repository==="christian-bick/edugraph-exercises" && /^[0-9a-f]{40}$/.test(run.dataset)
    ? "https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/"+run.dataset+"/"+
       c.id.replace(/^final_validation\//,"validation/").split("/").map(encodeURIComponent).join("/") : null;
  openModal("Image assessment",status(c)+`<code>${esc(c.id)}</code>`+
    (url?`<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">Open original image on Hugging Face ↗</a>`:"")+
    auditExample(c,tags)+tags("Correct gold labels",correct,"correct")+tags("Missing gold labels",c.missed,"missed")+tags("Extra labels",c.extra,"extra")+
    family+group("Raw output checks",`<p class="sub">${c.raw_valid?"Valid":"Invalid"} · ${c.findings.length?esc(c.findings.join(", ")):"No findings"}</p>`)+changes+
    `<div class="pager">${stepButton("example",index-1,"Previous",index===0)} ${fraction(index+1,entries.length)} ${stepButton("example",index+1,"Next",index+1===entries.length)}</div>`);
}
function stepButton(action,v,text,off){
  return `<button class="plain" data-action="${action}" data-value="${v}" ${off?"disabled":""}>${text}</button>`;
}
function slicePage(){return entries.slice(page*pageSize,(page+1)*pageSize);}
function pager(unit){
  const last=Math.min((page+1)*pageSize,entries.length);
  return `<div class="pager"><span aria-live="polite">${entries.length?num(page*pageSize+1)+"–"+num(last)+" of ":""}${num(entries.length)} ${unit}</span>
    <div class="actions">${stepButton("page",page-1,"Previous",!page)}${stepButton("page",page+1,"Next",last>=entries.length)}</div></div>`;
}
function refresh(){
  $("results").innerHTML=tab==="lenses"?(auditEnabled()?auditRows():lensRows()):tab==="labels"?labelRows():exampleRows();
  document.querySelector('[data-action="csv"]').disabled=!entries.length;
  const activeColumn=$("results").querySelector('th [data-value="'+sortKey+'"]');
  if(activeColumn) activeColumn.parentElement.setAttribute("aria-sort",descending?"descending":"ascending");
}
function exportCSV(){
  if(!entries.length) return;
  const keys=[...new Set(entries.flatMap(r=>Object.keys(r)))];
  const field=value=>{
    let s=value&&typeof value==="object"?JSON.stringify(value):String(value??"");
    if (/^[\s]*[=+@-]/.test(s)) s="'"+s;
    return '"'+s.replaceAll('"','""')+'"';
  };
  const lines=[keys.join(","),...entries.map(r=>keys.map(k=>field(r[k])).join(","))];
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([lines.join("\r\n")],{type:"text/csv;charset=utf-8"}));
  a.download=run.id+"-"+phase.epoch+"-"+tab+".csv";
  a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
function openModal(heading,body){
  $("modal-heading").textContent=heading;
  $("modal-body").innerHTML=body;
  if(!$("dialog").open) $("dialog").showModal();
  $("dialog").scrollTop=0;
  $("close").focus({preventScroll:true});
}
function runDetails(){
  openModal("Run details",group("Training configuration",rows([
    ["Run ID",run.id],["Model",run.model],["Method",run.method],["Hardware requested",run.devices+" × "+run.gpu],
    ["Global batch",run.batch],["Training images",num(run.counts.train)],["Validation images",num(run.counts.validation)],
    ["Reserved images",num(run.counts.final_validation)],["Selected epoch",run.selected],["Decision threshold",run.threshold],
    ["Cost estimate",run.budget==null?null:"$"+run.budget.toFixed(2)+" USD · preparation estimate, not billed cost"],
  ]))+group("Evaluation inputs",rows([["Dataset",run.repository+" · "+run.release],["Ontology",run.ontology],
    ["Scoring",run.schema===2?"Released active lenses":run.schema===1?"Historical gold-active lenses":"Explicit label sets"],
    ["Source","Saved metrics and prepared examples"],["Current view",phase.epoch==="final"?"Reserved final assessment":"Selection · epoch "+phase.epoch]]))+
    group("Reproducibility",rows([["Training commit",run.commit],["Model revision",run.revision],["Dataset revision",run.dataset],
      ["Ontology SHA-256",run.snapshot],["Catalog SHA-256",run.catalog],["Supervision SHA-256",run.supervision],
      ["Examples SHA-256",run.examples],["Metrics SHA-256",phase.sha],["Prompt SHA-256",run.prompt],["Lockfile SHA-256",run.lock]]))+
    (run.audit?group("Lens evaluation",rows(Object.entries(run.audit).filter(([k])=>k!=="members"))):"")+
    (phase.comparison?group("Comparison run",rows(Object.entries(phase.comparison).filter(([k])=>!["before","after"].includes(k)))):"")+
    group("Training environment",rows(Object.entries(run.runtime))));
}
document.querySelectorAll("[data-icon]").forEach(el=>el.innerHTML=icon(el.dataset.icon));
$("details").onclick=runDetails;
$("print").onclick=()=>window.print();
$("close").onclick=()=>$("dialog").close();
$("phase").innerHTML=phases.map(p=>`<option value="${p.epoch}">${p.epoch==="final"?"Final · epoch "+run.selected:
  "Epoch "+p.epoch+(p.epoch===run.selected?" · Selected":"")}</option>`).join("");
$("phase").onchange=e=>pick(e.target.value);
document.addEventListener("input",e=>{
  const key=e.target.dataset.filter;
  if(!key) return;
  filters[key]=e.target.value;
  page=0;
  if((key==="lens"||key==="outcome")&&tab==="examples"){
    if(key==="lens"&&["annotated","empty","emptyHits","inactiveHits"].includes(filters.outcome)) filters.outcome="";
    if(!auditOutcome(filters.outcome)&&!lensKeys().includes(filters.lens)) filters.lens="";
    render();
  } else refresh();
});
document.addEventListener("click",e=>{
  const node=e.target.closest("[data-action]");
  if(!node) return;
  const {action,value:v}=node.dataset;
  if($("dialog").open&&!["lens","example"].includes(action)) $("dialog").close();
  switch(action){
    case "tab": go(v); break;
    case "audit-open": go("lenses"); break;
    case "audit-lens": showAuditLens(v); break;
    case "audit-cases": go("examples",{lens:$("dialog").dataset.lens,outcome:v}); break;
    case "wrong": go("examples"); break;
    case "cases": go("examples",{outcome:v}); break;
    case "label": go("examples",{outcome:"",label:v}); break;
    case "lens": showLens(v); break;
    case "lens-labels": go("labels",{lens:v}); break;
    case "lens-cases": go("examples",{lens:$("dialog").dataset.lens,outcome:v}); break;
    case "lens-view": go("examples",{lens:$("dialog").dataset.lens,view:v,outcome:""}); break;
    case "view": go("examples",{view:v,outcome:""}); break;
    case "dimension": case "frequency": go("labels",{[action]:v}); break;
    case "reset": go(tab,{outcome:""}); break;
    case "clear-label": filters.label=""; page=0; render(); break;
    case "example": showExample(Number(v)); break;
    case "pick": pick(v); break;
    case "sort":
      descending=sortKey===v?!descending:v!=="name";
      sortKey=v; page=0; refresh();
      $("results").querySelector('[data-value="'+v+'"]').focus({preventScroll:true});
      break;
    case "series":
      if(visible.has(v)&&visible.size>1) visible.delete(v); else visible.add(v);
      node.setAttribute("aria-pressed",visible.has(v)); drawPlot(); break;
    case "page":
      page=Number(v); refresh(); $("results").scrollIntoView({block:"start"}); break;
    case "csv": exportCSV(); break;
  }
});
document.title="EduGraph · "+run.id;
window.addEventListener("resize",drawPlot);
resetFilters();
render();
