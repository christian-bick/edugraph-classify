// Use a single cohort throughout the lens overview. Older scores remain in the image record.
function auditEnabled() {return Boolean(phase.audit?.matched);}
function auditOutcome(key) {return ["outside","backed","rejected","omitted","found","surplus"].includes(key);}
function auditHeading(key) {
  return {outside:"Needs review",backed:"Explained by rules",rejected:"Ruled out",
          omitted:"Missed",found:"Correct",surplus:"Other extra labels"}[key];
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
    ${num(d.gold-d.tp)} missed labels · ${num(d.rejected+d.extras)} false positives · ${num(d.outside)} unscored predictions to review</span>
    ${link("audit-open","Review lenses")}</div>`;
}
function lensStats(d){
  const missed=d.gold-d.tp, extra=d.rejected+d.extras;
  return {...d,missed,extra,errors:extra+missed,recall:ratio(d.tp,d.gold),
    empty_rate:ratio(d.empty_hits,d.empty_decisions),outside_rate:ratio(d.hits,d.opportunities)};
}
function combined(values){
  const sum={};
  for(const row of Object.values(values)) for(const [key,n] of Object.entries(row)) sum[key]=(sum[key]||0)+n;
  return lensStats(sum);
}
function lensDelta(a,b){
  const delta=b-a;
  return label(delta===0?"No change":(delta>0?"+":"")+num(delta),delta===0?"neutral":delta<0?"up":"down");
}
function compareSummary(){
  const m=phase.comparison;
  if(!m) return "";
  const a=combined(m.before), b=combined(m.after);
  const pair=(title,x,y)=>`<div><span class="small">${title}</span><strong>${num(x)} → ${num(y)}</strong>${lensDelta(x,y)}</div>`;
  return `<section class="card paired"><div><h2>Change on ${num(m.matched)} shared images</h2>
    <p class="sub">K–12 epoch ${m.epoch} → this epoch · same rules</p></div>
    ${pair("Missed labels",a.missed,b.missed)}${pair("False positives",a.extra,b.extra)}
    ${pair("Needs review",a.outside,b.outside)}</section>`;
}
function auditPanel(){
  const d=lensStats(phase.audit.overall);
  const card=(kind,heading,n,detail)=>`<div class="lens-kpi ${kind}"><div class="small">${heading}</div>
    <div class="value">${n}</div><div class="small">${detail}</div></div>`;
  const cards=[
    card("good","Required labels found",pct(d.recall),fraction(d.tp,d.gold)+" correct · "+num(d.missed)+" missed"),
    card("bad","False positives",num(d.extra),num(d.rejected)+" where the whole lens was ruled out · "+num(d.extras)+" other extras"),
    card("watch","Unscored predictions to review",num(d.outside),num(d.inactive)+" unscored · "+num(d.backed)+" explained by rules")
  ].join("");
  const ranked=Object.entries(phase.audit.per_lens).map(([name,v])=>({name,...lensStats(v)}))
    .filter(r=>r.errors).sort((a,b)=>b.errors-a.errors).slice(0,2);
  const drivers=ranked.map(r=>link("audit-lens",title(r.name)+" · "+num(r.errors),r.name)).join("");
  return `<section class="lens-summary card">
      ${head("Lens performance",'<span class="small">'+auditCohort()+'</span>')}
      <div class="lens-totals">${cards}</div>
      ${drivers?`<div class="link-row audit-drivers"><strong>Most errors</strong>${drivers}</div>`:""}
    </section>
    ${compareSummary()}
    <section class="card audit-table">
      ${head("Results by lens",downloadButton())}
      <p class="sub">Errors include missed labels and false positives. Review counts are unscored. Select a lens for examples and trends.</p>
      <div id="results"></div>
      <details class="guide"><summary>How to read these counts</summary>
        <p><b>Found</b> shows recall. <b>Errors</b> adds missed labels and false positives. A wrong label can cause both.</p>
        <p><b>Predicted despite exclusion</b> shows how often the model predicted a label when the dataset excluded the entire lens. These false positives are included in errors.</p>
        <p><b>Review</b> counts predictions in unscored lenses where no rule calls for that family. They can still be legitimate. Predictions explained by a rule outside its usual domain are set aside.</p>
        ${run.schema===1?`<p>We used the ${esc(run.audit.release)} labels and rules on identical validation images matched by file content and view. ${num(phase.cases.length-phase.audit.matched)} images had no unique match. Original scores remain in Overview.</p>`:""}
        ${phase.comparison?`<p>Change in errors compares only the ${num(phase.comparison.matched)} shared images. All other columns cover the current cohort.</p>`:""}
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
        delta:b.errors-a.errors,previous_review:a.outside,current_review:b.outside});
    }
    return row;
  }));
  const headers=[["Lens","name"],["Found","recall"],["Missed","missed"],["False positives","extra"],
    ["Total errors","errors"],["Predicted despite exclusion","empty_rate"],["Review","outside"]];
  if(m) headers.push(["Δ errors","delta"]);
  const max=Math.max(1,...entries.map(d=>d.errors));
  return table(sortHeaders(headers),entries.map(r=>{
    const stopped=r.empty_rate;
    const mark=(n,color)=>n?`<strong class="${color}">${num(n)}</strong>`:'<span class="quiet">0</span>';
    return `<tr data-action="audit-lens" data-value="${esc(r.name)}">
      <td>${link("audit-lens",title(r.name),r.name)}</td>
      <td>${r.recall==null?"—":rate(r.recall,colors.micro)}<div class="counts">${fraction(r.tp,r.gold)} labels</div></td>
      <td>${mark(r.missed,"red")}</td><td>${mark(r.extra,"red")}</td>
      <td><div class="error-volume">${bar(r.errors/max,"var(--red)")}${mark(r.errors,"red")}</div></td>
      <td>${stopped==null?"—":rate(stopped,"var(--red)")}<div class="counts">${fraction(r.empty_hits,r.empty_decisions)} images</div></td>
      <td>${mark(r.outside,"amber")}<div class="counts">of ${num(r.inactive)} unscored</div></td>
      ${m?`<td>${lensDelta(r.previous_errors,r.current_errors)}</td>`:""}</tr>`;
  }).join(""));
}
function pairedLens(name){
  const m=phase.comparison;
  if(!m) return "";
  const a=lensStats(m.before[name]),b=lensStats(m.after[name]);
  const rows=[["Missed labels",a.missed,b.missed],["False positives",a.extra,b.extra],
    ["Of which ruled out",a.rejected,b.rejected],["Needs review",a.outside,b.outside]];
  return group("Same "+num(m.matched)+" validation images",table(["Measure","K–12 epoch "+m.epoch,"This epoch","Change"],
    rows.map(([title,x,y])=>`<tr><td>${title}</td><td>${num(x)}</td><td>${num(y)}</td><td>${lensDelta(x,y)}</td></tr>`).join("")));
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
    table(["Epoch","Found","Missed","False positives","Review"],epochs.map(p=>{
      const r=lensStats(p.audit.per_lens[lens]);
      return `<tr><td>${p===phase?"● ":""}${p.epoch}</td><td>${fraction(r.tp,r.gold)}</td><td>${num(r.missed)}</td><td>${num(r.extra)}</td><td>${num(r.outside)}</td></tr>`;
    }).join("")));
  const rules=new Set(phase.cases.flatMap(c=>c.audit?.rules[lens]||[]));
  openModal(title(lens),`<p class="small">${auditCohort()}</p>`+
    group("Scored predictions",`<p class="sub">${fraction(d.tp,d.gold)} required labels found. Of ${num(d.extra)} false positives, ${num(d.rejected)} occurred on images that excluded this entire lens.</p>
      <p class="sub">The model predicted a label on ${fraction(d.empty_hits,d.empty_decisions)} images where none applied.</p>`)+
    group("Unscored predictions",`<p class="sub">${num(d.inactive)} total · ${num(d.backed)} explained by a requirement for this family · ${num(d.outside)} to review.</p>
      <p class="sub">Without a requirement, the model predicted this family on ${fraction(d.hits,d.opportunities)} unscored images.</p>`+
      (rules.size?`<p class="sub">Requirements · ${esc([...rules].sort().join(", "))}</p>`:""))+
    (actions?group("Inspect examples",`<div class="link-row">${actions}</div>`):"")+
    pairedLens(lens)+
    (counts?group("By label",table(["Label","Found","Missed","Extra","Review","Explained"],counts)):"")+trend+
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
    ${tags("Correct",a.found,"correct")}${tags("Missed",a.omitted,"extra")}
    ${tags("Ruled out",a.rejected,"extra")}${tags("Other false positives",a.surplus,"extra")}
    ${tags("Needs review",a.outside,"missed")}
    ${tags("Explained by rules",a.backed,"ignored")}${evidence}</div>`;
}
