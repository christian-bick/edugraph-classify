// Use a single cohort throughout the lens overview. Older scores remain in the image record.
function auditEnabled() {return Boolean(phase.audit?.matched);}
function auditOutcome(key) {return ["outside","backed","rejected","omitted","found","surplus"].includes(key);}
function auditHeading(key) {
  return {outside:"Outside rules",backed:"Rule-linked",rejected:"No reference member",
          omitted:"Missed",found:"Confirmed matches",surplus:"Other additional labels"}[key];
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
    ${num(d.gold-d.tp)} missed labels · ${num(d.rejected+d.extras)} additional labels · ${num(d.outside)} unscored predictions outside rules</span>
    ${link("audit-open","Review lenses")}</div>`;
}
function lensStats(d){
  const missed=d.gold-d.tp, extra=d.rejected+d.extras;
  return {...d,missed,extra,errors:extra+missed,relative:ratio(d.outside,d.tp),recall:ratio(d.tp,d.gold),
    empty_rate:ratio(d.empty_hits,d.empty_decisions),outside_rate:ratio(d.hits,d.opportunities)};
}
function combined(values){
  const sum={};
  for(const row of Object.values(values)) for(const [key,n] of Object.entries(row)) sum[key]=(sum[key]||0)+n;
  return lensStats(sum);
}
function multiple(value) {
  return value==null?"—":value>0&&value<.01?"<0.01×":value.toFixed(value>=10?1:2)+"×";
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
    ${pair("Required labels found",pct(a.recall),pct(b.recall))}${pair("Additional labels",num(a.extra),num(b.extra))}
    ${pair("Outside rules",num(a.outside),num(b.outside))}${pair("Per confirmed match",multiple(a.relative),multiple(b.relative))}</section>`;
}
function auditPanel(){
  const d=lensStats(phase.audit.overall);
  const ranked=Object.entries(phase.audit.per_lens).map(([name,v])=>({name,...lensStats(v)}))
    .filter(r=>r.relative!=null && r.relative>0).sort((a,b)=>b.relative-a.relative).slice(0,2);
  const drivers=ranked.map(r=>link("audit-lens",title(r.name)+" · "+multiple(r.relative),r.name)).join("");
  return `<section class="lens-summary card">
      ${head("Lens performance",'<span class="small">'+auditCohort()+'</span>')}
      <div class="lens-totals">
        <section class="lens-kpi good">
          <h3>Under supervision <span>Exact assessment</span></h3>
          <div class="value">${pct(d.recall)} <small>of required labels found</small></div>
          <p>${num(d.tp)} matches · ${num(d.missed)} missed · ${num(d.extra)} additional labels</p>
        </section>
        <section class="lens-kpi watch">
          <h3>Outside supervision <span>Estimate</span></h3>
          <div class="value">${multiple(d.relative)} <small>outside rules per confirmed match</small></div>
          <p>${num(d.inactive)} predictions · ${num(d.backed)} rule-linked · ${num(d.outside)} outside rules</p>
        </section>
      </div>
      ${drivers?`<div class="link-row audit-drivers"><strong>Highest ratios</strong>${drivers}</div>`:""}
    </section>
    ${compareSummary()}
    <section class="card audit-table">
      ${head("Results by lens",downloadButton())}
      <p class="sub">The ratio compares predictions outside the rules with confirmed matches. A high ratio warrants a closer look. Unscored labels can still be valid.</p>
      <div id="results"></div>
      <details class="guide"><summary>How to read these counts</summary>
        <p><b>Under supervision</b> compares predictions directly with reference labels. Additional labels include predictions on images where the lens was assessed and no member was recorded.</p>
        <p><b>Outside supervision</b> covers images where the lens was unassessed. A rule can call for the family if the domain restriction is lifted. We set these rule-linked predictions aside.</p>
        <p><b>Ratio</b> divides the remaining unscored predictions by confirmed matches. It measures relative volume. The error probability is unknown. Small samples and different amounts of supervision can inflate it. A dash means no confirmed matches.</p>
        ${run.schema===1?`<p>We used the ${esc(run.audit.release)} labels and rules on identical validation images matched by file content and view. ${num(phase.cases.length-phase.audit.matched)} images had no unique match. Original scores remain in Overview.</p>`:""}
        ${phase.comparison?`<p>Change in ratio compares only the ${num(phase.comparison.matched)} shared images. All other columns cover the current cohort.</p>`:""}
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
        previous_ratio:a.relative,current_ratio:b.relative,delta:a.relative==null||b.relative==null?null:b.relative-a.relative,
        previous_review:a.outside,current_review:b.outside});
    }
    return row;
  }));
  const headers=[["Lens","name"],["Found","recall"],["Missed","missed"],["Additional","extra"],
    ["Predictions","inactive"],["Rule-linked","backed"],["Outside rules","outside"],["Ratio","relative"]];
  if(m) headers.push(["Δ ratio","delta"]);
  const max=Math.max(1,...entries.map(d=>d.relative||0));
  const headings=`<tr class="bands"><th></th><th scope="colgroup" colspan="3">Under supervision · exact</th>
    <th scope="colgroup" colspan="${m?5:4}">Outside supervision · estimate</th></tr>`;
  const body=entries.map(r=>{
    const diff=r.delta==null?"—":(r.delta>0?"+":r.delta<0?"−":"")+multiple(Math.abs(r.delta));
    const signal=multiple(r.relative);
    return `<tr data-action="audit-lens" data-value="${esc(r.name)}">
      <td>${link("audit-lens",title(r.name),r.name)}</td>
      <td>${r.recall==null?"—":rate(r.recall,colors.micro)}<div class="counts">${fraction(r.tp,r.gold)} labels</div></td>
      <td>${num(r.missed)}</td><td>${num(r.extra)}</td>
      <td>${num(r.inactive)}</td><td>${num(r.backed)}</td><td>${num(r.outside)}</td>
      <td><div class="relative-volume">${r.relative==null?"":bar(r.relative/max,"#d59937")}<strong>${signal}</strong></div></td>
      ${m?`<td>${diff}</td>`:""}</tr>`;
  }).join("");
  return table(sortHeaders(headers),body,headings);
}
function pairedLens(name){
  const m=phase.comparison;
  if(!m) return "";
  const a=lensStats(m.before[name]),b=lensStats(m.after[name]);
  const rows=[["Confirmed matches",a.tp,b.tp],["Missed labels",a.missed,b.missed],["Additional labels",a.extra,b.extra],
    ["Without reference member",a.rejected,b.rejected],["Outside rules",a.outside,b.outside]];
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
    table(["Epoch","Found","Missed","Additional","Outside rules","Ratio"],epochs.map(p=>{
      const r=lensStats(p.audit.per_lens[lens]);
      return `<tr><td>${p===phase?"● ":""}${p.epoch}</td><td>${fraction(r.tp,r.gold)}</td><td>${num(r.missed)}</td><td>${num(r.extra)}</td><td>${num(r.outside)}</td><td>${multiple(r.relative)}</td></tr>`;
    }).join("")));
  const rules=new Set(phase.cases.flatMap(c=>c.audit?.rules[lens]||[]));
  openModal(title(lens),`<p class="small">${auditCohort()}</p>`+
    group("Under supervision · exact assessment",`<p class="sub">${fraction(d.tp,d.gold)} required labels found. Of ${num(d.extra)} additional labels, ${num(d.rejected)} occurred where the reference contained no member of this lens.</p>
      <p class="sub">The model predicted a label on ${fraction(d.empty_hits,d.empty_decisions)} images with an empty supervised lens.</p>`)+
    group("Outside supervision · estimate",`<p class="sub">${num(d.inactive)} unscored predictions · ${num(d.backed)} rule-linked · ${num(d.outside)} outside rules.</p>
      <p class="sub">${num(d.outside)} outside rules ÷ ${num(d.tp)} confirmed matches = ${multiple(d.relative)}. These predictions may be valid.</p>
      <p class="sub">Without a requirement, the model predicted this family on ${fraction(d.hits,d.opportunities)} unscored images.</p>`+
      (rules.size?`<p class="sub">Requirements · ${esc([...rules].sort().join(", "))}</p>`:""))+
    (actions?group("Inspect examples",`<div class="link-row">${actions}</div>`):"")+
    pairedLens(lens)+
    (counts?group("By label",table(["Label","Found","Missed","Additional","Outside rules","Rule-linked"],counts)):"")+trend+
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
    ${tags("No reference member",a.rejected,"neutral")}${tags("Other additional labels",a.surplus,"neutral")}
    ${tags("Outside rules · unscored",a.outside,"missed")}
    ${tags("Rule-linked · unscored",a.backed,"ignored")}${evidence}</div>`;
}
