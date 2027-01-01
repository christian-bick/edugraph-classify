// Use a single cohort throughout the lens overview. Older scores remain in the image record.
function auditEnabled() {return Boolean(phase.audit?.matched);}
function auditOutcome(key) {return ["outside","backed","rejected","omitted","found","surplus"].includes(key);}
function auditHeading(key) {
  return {outside:"Unlinked",backed:"Rule-linked",rejected:"No reference member",
          omitted:"Missed",found:"Confirmed matches",surplus:"Other false positives"}[key];
}
function auditCohort() {
  const {matched,changed}=phase.audit;
  return esc(run.audit.release)+" · "+(run.schema===1?
    fraction(matched,phase.cases.length)+" images matched · "+num(changed)+" with updated labels":
    num(matched)+" images");
}
function auditSummary() {
  if(!auditEnabled()) return "";
  const d=phase.audit.overall;
  return `<div class="side-note row audit-note"><span><strong>Lens performance · ${auditCohort()}</strong><br>
    ${num(d.gold-d.tp)} missed labels · ${num(d.rejected+d.extras)} supervised false positives · ${num(d.outside)} unscored predictions outside rules</span>
    ${link("audit-open","Review lenses")}</div>`;
}
function lensStats(d){
  const missed=d.gold-d.tp, extra=d.rejected+d.extras;
  return {...d,missed,extra,errors:extra+missed,recall:ratio(d.tp,d.gold),
    fp_per_expected:ratio(extra,d.gold),unlinked_per_linked:ratio(d.outside,d.backed),
    empty_rate:ratio(d.empty_hits,d.empty_decisions),outside_rate:ratio(d.hits,d.opportunities)};
}
function combined(values){
  const sum={};
  for(const row of Object.values(values)) for(const [key,n] of Object.entries(row)) sum[key]=(sum[key]||0)+n;
  return lensStats(sum);
}
function lensPercent(n,d){
  return n && !d?"All":pct(ratio(n,d));
}
function lensRate(n,d,kind){
  if(!n && !d) return "—";
  // Only the width saturates. Keep the original color scale even above 100%.
  const width=d?Math.min(n/d,1):1;
  const share=kind==="found"?width:d/(n+d);
  const estimate=kind==="unlinked";
  const tone=estimate?Math.sqrt(share):share**2;
  const from=estimate?"#c67b13":tone<.6?"#c44440":"#cf870e";
  const to=estimate?"#087f85":tone<.6?"#cf870e":"#078673";
  const mix=estimate?tone:tone<.6?tone/.6:(tone-.6)/.4;
  const color=`color-mix(in oklab, ${from}, ${to} ${100*mix}%)`;
  return `<div class="rate lens-rate" style="--tone:${color}">${bar(width,"var(--tone)")}<b>${lensPercent(n,d)}</b></div>`;
}
function lensSortValue(row,key){
  // "All" sorts above finite ratios. A genuinely empty comparison stays last.
  if(key==="unlinked_per_linked" && row.outside && !row.backed) return Infinity;
  if(key==="fp_per_expected" && row.extra && !row.gold) return Infinity;
  return row[key];
}
function lowSupport(a,b){
  return lensSortValue(b,"unlinked_per_linked")-lensSortValue(a,"unlinked_per_linked") || b.outside-a.outside;
}
function lensDelta(a,b,positive){
  const delta=b-a;
  return label(delta===0?"No change":(delta>0?"+":"")+num(delta),delta===0?"neutral":(delta>0)===positive?"up":"neutral");
}
function compareSummary(){
  const m=phase.comparison;
  if(!m) return "";
  const a=combined(m.before), b=combined(m.after);
  const pair=(title,x,y)=>`<div><span class="small">${title}</span><strong>${x} → ${y}</strong></div>`;
  return `<section class="card paired"><div><h2>Change on ${num(m.matched)} shared images</h2>
    <p class="sub">K–12 epoch ${m.epoch} → this epoch · same rules</p></div>
    ${pair("Required labels found",pct(a.recall),pct(b.recall))}${pair("False positives / expected",lensPercent(a.extra,a.gold),lensPercent(b.extra,b.gold))}
    ${pair("Unlinked",num(a.outside),num(b.outside))}${pair("Unlinked / linked",lensPercent(a.outside,a.backed),lensPercent(b.outside,b.backed))}</section>`;
}
function auditPanel(){
  const d=lensStats(phase.audit.overall);
  const ranked=Object.entries(phase.audit.per_lens).map(([name,v])=>({name,...lensStats(v)}))
    .filter(r=>r.outside>0).sort(lowSupport).slice(0,2);
  const drivers=ranked.map(r=>link("audit-lens",title(r.name)+" · "+fraction(r.outside,r.backed),r.name)).join("");
  return `<section class="lens-summary card">
      ${head("Lens performance",'<span class="small">'+auditCohort()+'</span>')}
      <div class="lens-totals">
        <section class="lens-kpi good">
          <h3>Under supervision <span>Exact assessment</span></h3>
          <div class="value">${pct(d.recall)} <small>of required labels found</small></div>
          <p>${num(d.tp)} matches · ${num(d.missed)} missed · ${num(d.extra)} false positives</p>
        </section>
        <section class="lens-kpi watch">
          <h3>Outside supervision <span>Estimate</span></h3>
          <div class="value">${lensPercent(d.outside,d.backed)} <small>unlinked / rule-linked</small></div>
          <p>${num(d.inactive)} predictions · ${num(d.backed)} rule-linked · ${num(d.outside)} unlinked</p>
        </section>
      </div>
      ${drivers?`<div class="link-row audit-drivers"><strong>Lowest rule support</strong>${drivers}</div>`:""}
    </section>
    ${compareSummary()}
    <section class="card audit-table">
      ${head("Results by lens",downloadButton())}
      <p class="sub">Higher is better for Found. Lower is better for False Positives and Unlinked / linked. Bars stop at 100%. Unlinked predictions can still be valid.</p>
      <div id="results"></div>
      <details class="guide"><summary>How to read these counts</summary>
        <p><b>Found</b> divides matches by expected labels. <b>False Positives</b> divides predictions absent from the supervised reference by those same expected labels, including misses.</p>
        <p><b>Outside supervision</b> covers unscored predictions. A prediction is rule-linked if lifting the domain restriction would require this family. Divide unlinked predictions by rule-linked predictions. A high ratio with many unlinked predictions warrants review.</p>
        <p><b>Bars</b> show up to 100%. Percentages and colors use the full ratio. <b>All</b> means the left count is positive and the right count is zero. A dash means both counts are zero.</p>
        ${run.schema===1?`<p>We used the ${esc(run.audit.release)} labels and rules on identical validation images matched by file content and view. ${num(phase.cases.length-phase.audit.matched)} images had no unique match. Original scores remain in Overview.</p>`:""}
        ${phase.comparison?`<p>Δ ratio shows the change in unlinked / linked in percentage points on ${num(phase.comparison.matched)} shared images. It requires rule-linked predictions from both models. All other columns cover the current cohort.</p>`:""}
      </details>
    </section>`;
}
function auditRows(){
  const m=phase.comparison;
  entries=sortRows(Object.entries(phase.audit.per_lens).map(([name,d])=>{
    const row={name,...lensStats(d)};
    if(m){
      const a=lensStats(m.before[name]), b=lensStats(m.after[name]);
      Object.assign(row,{paired_images:m.matched,previous_errors:a.errors,current_errors:b.errors,
        previous_unlinked_per_linked:a.unlinked_per_linked,current_unlinked_per_linked:b.unlinked_per_linked,
        ratio_delta:a.unlinked_per_linked==null||b.unlinked_per_linked==null?null:b.unlinked_per_linked-a.unlinked_per_linked,
        previous_review:a.outside,current_review:b.outside});
    }
    return row;
  }),lensSortValue);
  const headers=[["Lens","name"],["Found","recall"],["Missed","missed"],["False Positives","fp_per_expected"],
    ["Predictions","inactive"],["Rule-linked","backed"],["Unlinked","outside"],["Unlinked / linked","unlinked_per_linked"]];
  if(m) headers.push(["Δ ratio","ratio_delta"]);
  const headings=`<tr class="bands"><th></th><th scope="colgroup" colspan="3">Under supervision · exact</th>
    <th scope="colgroup" colspan="${m?5:4}">Outside supervision · estimate</th></tr>`;
  const cell=(n,d,kind,hint)=>`<td title="${hint}">${lensRate(n,d,kind)}<div class="counts">${fraction(n,d)} labels</div></td>`;
  const body=entries.map(r=>{
    const diff=r.ratio_delta;
    return `<tr data-action="audit-lens" data-value="${esc(r.name)}">
      <td>${link("audit-lens",title(r.name),r.name)}</td>
      ${cell(r.tp,r.gold,"found","Found / expected labels")}
      <td>${num(r.missed)}</td>
      ${cell(r.extra,r.gold,"fp","False positives / expected labels")}
      <td>${num(r.inactive)}</td><td>${num(r.backed)}</td><td>${num(r.outside)}</td>
      ${cell(r.outside,r.backed,"unlinked","Unlinked / rule-linked predictions")}
      ${m?`<td>${diff==null?"—":(diff>0?"+":"")+(100*diff).toFixed(2)+" pp"}</td>`:""}</tr>`;
  }).join("");
  return table(sortHeaders(headers),body,headings);
}
function pairedLens(name){
  const m=phase.comparison;
  if(!m) return "";
  const a=lensStats(m.before[name]),b=lensStats(m.after[name]);
  const rows=[["Confirmed matches",a.tp,b.tp],["Missed labels",a.missed,b.missed],["False Positives",a.extra,b.extra],
    ["Without reference member",a.rejected,b.rejected],["Rule-linked",a.backed,b.backed],["Unlinked",a.outside,b.outside]];
  return group("Same "+num(m.matched)+" validation images",table(["Measure","K–12 epoch "+m.epoch,"This epoch","Change"],
    rows.map(([title,x,y])=>`<tr><td>${title}</td><td>${num(x)}</td><td>${num(y)}</td><td>${lensDelta(x,y,title==="Confirmed matches")}</td></tr>`).join("")));
}
function showAuditLens(lens){
  const d=lensStats(phase.audit.per_lens[lens]);
  const keys=["found","omitted","rejected","surplus","outside","backed"];
  const values=[d.tp,d.missed,d.rejected,d.extras,d.outside,d.backed];
  const actions=keys.map((k,i)=>values[i]?link("audit-cases",auditHeading(k)+" · "+num(values[i]),k):"").join("");
  const labels=Object.entries(phase.audit.labels).filter(([name])=>run.audit.members[name]===lens);
  const counts=labels.map(([name,r])=>`<tr><td>${esc(name)}</td>
    ${[r.found,r.omitted,(r.rejected||0)+(r.surplus||0),r.outside,r.backed].map(n=>`<td>${num(n||0)}</td>`).join("")}</tr>`).join("");
  const trend=phase.epoch==="final"||epochs.length<2?"":group("Validation by epoch",
    table(["Epoch","Found","Missed","False Positives","Unlinked / linked","Ratio"],epochs.map(p=>{
      const r=lensStats(p.audit.per_lens[lens]);
      return `<tr><td>${p===phase?"● ":""}${p.epoch}</td><td>${fraction(r.tp,r.gold)}</td><td>${num(r.missed)}</td><td>${fraction(r.extra,r.gold)}</td><td>${fraction(r.outside,r.backed)}</td><td>${lensPercent(r.outside,r.backed)}</td></tr>`;
    }).join("")));
  const rules=new Set(phase.cases.flatMap(c=>c.audit?.rules[lens]||[]));
  openModal(title(lens),`<p class="small">${auditCohort()}</p>`+
    group("Under supervision · exact assessment",`<p class="sub">${fraction(d.tp,d.gold)} required labels found. Of ${num(d.extra)} false positives, ${num(d.rejected)} occurred where the reference contained no member of this lens.</p>
      <p class="sub">False positives / expected · ${fraction(d.extra,d.gold)} · ${lensPercent(d.extra,d.gold)}</p>
      <p class="sub">The model predicted a label on ${fraction(d.empty_hits,d.empty_decisions)} images with an empty supervised lens.</p>`)+
    group("Outside supervision · estimate",`<p class="sub">${num(d.inactive)} unscored predictions · ${num(d.backed)} rule-linked · ${num(d.outside)} unlinked.</p>
      <p class="sub">Unlinked / rule-linked · ${fraction(d.outside,d.backed)} · ${lensPercent(d.outside,d.backed)}. Unlinked predictions may be valid.</p>
      <p class="sub">Without a requirement, the model predicted this family on ${fraction(d.hits,d.opportunities)} unscored images.</p>`+
      (rules.size?`<p class="sub">Requirements · ${esc([...rules].sort().join(", "))}</p>`:""))+
    (actions?group("Inspect examples",`<div class="link-row">${actions}</div>`):"")+
    pairedLens(lens)+
    (counts?group("By label",table(["Label","Found","Missed","False Positives","Unlinked","Rule-linked"],counts)):"")+trend+
    (Object.hasOwn(phase.lenses.per_lens,lens)?link("lens",run.schema===1?"Original scores and views":"Questions and solutions",lens):""));
  $("dialog").dataset.lens=lens;
}
function auditExample(c,tags){
  if(!auditEnabled()) return "";
  if(!c.audit) return '<div class="side-note">No matching image for this comparison.</div>';
  const a=c.audit;
  const evidence=Object.entries(a.rules).map(([lens,ids])=>
    `<p class="sub">${title(lens)} · ${esc(ids.join(", "))}</p>`).join("");
  return `<div class="side-note audit-detail"><h3>Lens results · ${esc(run.audit.release)}</h3>
    ${a.changed?`<details><summary>Updated reference labels</summary><p>${esc(a.gold.join(", "))}</p></details>`:""}
    ${tags("Confirmed matches",a.found,"correct")}${tags("Missed",a.omitted,"neutral")}
    ${tags("No reference member",a.rejected,"neutral")}${tags("Other false positives",a.surplus,"neutral")}
    ${tags("Unlinked · unscored",a.outside,"neutral")}
    ${tags("Rule-linked · unscored",a.backed,"ignored")}${evidence}</div>`;
}
