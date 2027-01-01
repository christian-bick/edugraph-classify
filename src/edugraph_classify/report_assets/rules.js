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
  // A / B is the displayed quotient. A / (A + B) gives a bounded bar and sort key even at A : 0.
  return {...d,missed,extra,errors:extra+missed,recall:ratio(d.tp,d.gold),
    expected_per_fp:ratio(d.gold,extra),expected_share:ratio(d.gold,d.gold+extra),
    linked_per_unlinked:ratio(d.backed,d.outside),linked_share:ratio(d.backed,d.backed+d.outside),
    empty_rate:ratio(d.empty_hits,d.empty_decisions),outside_rate:ratio(d.hits,d.opportunities)};
}
function combined(values){
  const sum={};
  for(const row of Object.values(values)) for(const [key,n] of Object.entries(row)) sum[key]=(sum[key]||0)+n;
  return lensStats(sum);
}
function multiple(value) {
  if(value==null) return "—";
  if(!value) return "0×";
  return value<.001?"&lt;0.001×":value.toFixed(value<.1?3:2)+"×";
}
function lensRate(share,text,estimate=false){
  if(share==null) return "—";
  // Fixed scales keep the same ratio the same color across lenses and epochs.
  const tone=estimate?Math.sqrt(share):share**2;
  const from=estimate?"#c67b13":tone<.6?"#c44440":"#cf870e";
  const to=estimate?"#087f85":tone<.6?"#cf870e":"#078673";
  const mix=estimate?tone:tone<.6?tone/.6:(tone-.6)/.4;
  const color=`color-mix(in oklab, ${from}, ${to} ${100*mix}%)`;
  return `<div class="rate lens-rate" style="--tone:${color}">${bar(share,"var(--tone)")}<b>${text}</b></div>`;
}
function linkedRatio(d){
  return d.backed && !d.outside?"All linked":multiple(d.linked_per_unlinked);
}
function lowSupport(a,b){
  return a.linked_share-b.linked_share || b.outside-a.outside;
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
    ${pair("Required labels found",pct(a.recall),pct(b.recall))}${pair("False positives",num(a.extra),num(b.extra))}
    ${pair("Unlinked",num(a.outside),num(b.outside))}${pair("Linked / unlinked",linkedRatio(a),linkedRatio(b))}</section>`;
}
function auditPanel(){
  const d=lensStats(phase.audit.overall);
  const ranked=Object.entries(phase.audit.per_lens).map(([name,v])=>({name,...lensStats(v)}))
    .filter(r=>r.outside>0).sort(lowSupport).slice(0,2);
  const drivers=ranked.map(r=>link("audit-lens",title(r.name)+" · "+fraction(r.backed,r.outside),r.name)).join("");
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
          <div class="value">${linkedRatio(d)} <small>rule-linked / unlinked</small></div>
          <p>${num(d.inactive)} predictions · ${num(d.backed)} rule-linked · ${num(d.outside)} unlinked</p>
        </section>
      </div>
      ${drivers?`<div class="link-row audit-drivers"><strong>Lowest rule support</strong>${drivers}</div>`:""}
    </section>
    ${compareSummary()}
    <section class="card audit-table">
      ${head("Results by lens",downloadButton())}
      <p class="sub">Compare expected labels with false positives, then rule-linked predictions with unlinked ones. Shorter bars flag low ratios. Unlinked predictions can still be valid.</p>
      <div id="results"></div>
      <details class="guide"><summary>How to read these counts</summary>
        <p><b>Found</b> is the share of expected labels the model found. Expected includes both matches and misses. <b>False Positives</b> counts predictions absent from the supervised reference. The figure below each count divides expected labels by false positives.</p>
        <p><b>Outside supervision</b> covers unscored predictions. A prediction is rule-linked if lifting the domain restriction would require this family. The last ratio divides rule-linked predictions by all other unscored predictions. A low ratio with many unlinked predictions warrants review.</p>
        <p><b>Bars</b> move toward teal as the value rises. For a ratio of A to B the bar shows A’s share of their combined count. Equal counts fill half the bar. Zero on the right fills it completely. A dash means there is no comparison. Check sample sizes before drawing conclusions.</p>
        ${run.schema===1?`<p>We used the ${esc(run.audit.release)} labels and rules on identical validation images matched by file content and view. ${num(phase.cases.length-phase.audit.matched)} images had no unique match. Original scores remain in Overview.</p>`:""}
        ${phase.comparison?`<p>Δ linked shows the change in the rule-linked share of unscored predictions in percentage points on ${num(phase.comparison.matched)} shared images. All other columns cover the current cohort.</p>`:""}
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
        previous_linked_share:a.linked_share,current_linked_share:b.linked_share,
        linked_share_delta:a.linked_share==null||b.linked_share==null?null:b.linked_share-a.linked_share,
        previous_review:a.outside,current_review:b.outside});
    }
    return row;
  }));
  const headers=[["Lens","name"],["Found","recall"],["Missed","missed"],["False Positives","extra"],
    ["Predictions","inactive"],["Rule-linked","backed"],["Unlinked","outside"],["Linked / unlinked","linked_share"]];
  if(m) headers.push(["Δ linked","linked_share_delta"]);
  const headings=`<tr class="bands"><th></th><th scope="colgroup" colspan="3">Under supervision · exact</th>
    <th scope="colgroup" colspan="${m?5:4}">Outside supervision · estimate</th></tr>`;
  const body=entries.map(r=>{
    const diff=r.linked_share_delta;
    const fpRatio=r.gold && !r.extra?"No false positives":fraction(r.gold,r.extra)+" = "+multiple(r.expected_per_fp);
    return `<tr data-action="audit-lens" data-value="${esc(r.name)}">
      <td>${link("audit-lens",title(r.name),r.name)}</td>
      <td>${lensRate(r.recall,pct(r.recall))}<div class="counts">${fraction(r.tp,r.gold)} labels</div></td>
      <td>${num(r.missed)}</td>
      <td title="Expected labels / false positives">${lensRate(r.expected_share,num(r.extra))}
        <div class="counts">${r.expected_share==null?"0 expected · 0 FP":fpRatio}</div></td>
      <td>${num(r.inactive)}</td><td>${num(r.backed)}</td><td>${num(r.outside)}</td>
      <td>${lensRate(r.linked_share,linkedRatio(r),true)}
        <div class="counts">${r.linked_share==null?"No predictions":fraction(r.backed,r.outside)}</div></td>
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
    table(["Epoch","Found","Missed","False Positives","Linked / unlinked","Ratio"],epochs.map(p=>{
      const r=lensStats(p.audit.per_lens[lens]);
      return `<tr><td>${p===phase?"● ":""}${p.epoch}</td><td>${fraction(r.tp,r.gold)}</td><td>${num(r.missed)}</td><td>${num(r.extra)}</td><td>${fraction(r.backed,r.outside)}</td><td>${linkedRatio(r)}</td></tr>`;
    }).join("")));
  const rules=new Set(phase.cases.flatMap(c=>c.audit?.rules[lens]||[]));
  openModal(title(lens),`<p class="small">${auditCohort()}</p>`+
    group("Under supervision · exact assessment",`<p class="sub">${fraction(d.tp,d.gold)} required labels found. Of ${num(d.extra)} false positives, ${num(d.rejected)} occurred where the reference contained no member of this lens.</p>
      <p class="sub">Expected / false positives · ${fraction(d.gold,d.extra)}${d.extra?" = "+multiple(d.expected_per_fp):""}</p>
      <p class="sub">The model predicted a label on ${fraction(d.empty_hits,d.empty_decisions)} images with an empty supervised lens.</p>`)+
    group("Outside supervision · estimate",`<p class="sub">${num(d.inactive)} unscored predictions · ${num(d.backed)} rule-linked · ${num(d.outside)} unlinked.</p>
      <p class="sub">Rule-linked / unlinked · ${linkedRatio(d)}. Unlinked predictions may be valid.</p>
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
