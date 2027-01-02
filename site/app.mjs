const $=id=>document.getElementById(id);
let index,current,request=0,undoNote=null,timer=null,phase=0;
const NS='http://www.w3.org/2000/svg';
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const hash=async b=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),v=>v.toString(16).padStart(2,'0')).join('');
async function verified(file,expected){const response=await fetch(file,{cache:'no-store'});if(!response.ok)throw Error(`Could not load ${file} (HTTP ${response.status}).`);const bytes=await response.arrayBuffer();if(await hash(bytes)!==expected)throw Error(`Evidence checksum mismatch: ${file}.`);return JSON.parse(new TextDecoder().decode(bytes));}
const sigmoid=x=>Math.exp(-Math.log(1+Math.exp(-x)));
const condition=()=>index.conditions.indexOf(`${document.querySelector('[name=shape]:checked').value}_${$('fraction').value}`);
const policy=()=>Number($('policy').value);
function options(id,values,preferred){const select=$(id),old=preferred??select.value;select.replaceChildren(...values.map(([value,label])=>new Option(label,String(value))));if(values.some(v=>String(v[0])===String(old)))select.value=String(old);}
function pool(){return index.cases.filter(c=>c.kind===$('kind').value);}
function cascade(changed){let rows=pool();const fields=[['source','source'],['neuron','neuron'],['trial','trial'],['seed','seed']];const from=changed===true?-1:fields.findIndex(([id])=>id===changed);for(let i=0;i<fields.length;i++){const [id,key]=fields[i];if(i>from){const values=[...new Set(rows.map(c=>c[key]))];options(id,values.map(v=>[v,key==='neuron'?`Neuron ${Number(v)+1}`:key==='trial'?`Trial ${v}`:v]));}rows=rows.filter(c=>String(c[key])===$(id).value);}loadCase();}
const compactChart=matchMedia('(max-width: 760px)');
function svgChart(series,{mask=null,events=[],signed=false,title='Saved trial trace',height=270}={}){
 const compact=compactChart.matches;
 const w=compact?300:1000,h=height,left=58,right=compact?30:16,top=20,bottom=34,all=series.flatMap(s=>s.values.filter(v=>v!==null));let min=signed?Math.min(0,...all):0,max=Math.max(...all,.001);if(max===min)max=min+1;const x=i=>left+i/123*(w-left-right),y=v=>h-bottom-(v-min)/(max-min)*(h-bottom-top);
 let out=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}"><title>${esc(title)}</title>`;
 const binWidth=x(1)-x(0);
 if(mask)for(let i=0;i<124;i++)if(!mask[i])out+=`<rect x="${compact?x(i)-binWidth/2:x(i)-3.7}" y="${top}" width="${compact?binWidth:8}" height="${h-top-bottom}" fill="var(--accent)" opacity=".12"/>`;
 for(let j=0;j<4;j++){const v=min+(max-min)*j/3;out+=`<line x1="${left}" x2="${w-right}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)" opacity=".5"/><text x="${left-8}" y="${y(v)+4}" text-anchor="end">${v.toFixed(2)}</text>`;}
 for(const bin of [0,40,80,123])out+=`<text x="${x(bin)}" y="${h-8}" text-anchor="${bin===123&&!compact?"end":"middle"}">${bin*25} ms</text>`;
 for(const bin of events)out+=`<line x1="${x(bin)}" x2="${x(bin)}" y1="${top}" y2="${h-bottom}" stroke="var(--muted)" stroke-dasharray="2 5"/>`;
 for(const s of series){let d='',previous=false;s.values.forEach((v,i)=>{if(v===null){previous=false;return;}d+=`${previous?'L':'M'}${x(i).toFixed(2)},${y(v).toFixed(2)} `;previous=true;});out+=`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width??2}" ${s.dash?'stroke-dasharray="6 5"':''}/>`;}
 return out+'</svg>';
}
async function loadCase(){const n=++request;current=null;$('case-view').setAttribute('aria-busy','true');$('load-status').textContent='Checking selected trial…';$('retry').hidden=true;const meta=pool().find(c=>c.source===$('source').value&&String(c.neuron)===$('neuron').value&&String(c.trial)===$('trial').value&&String(c.seed)===$('seed').value);try{const data=await verified(meta.file,meta.sha256);if(n!==request)return;current={data,meta};$('load-status').textContent=`Checksum verified · ${meta.kind} · sample ${index.cases.indexOf(meta)+1} of ${index.cases.length}`;render();loadNote();$('case-view').setAttribute('aria-busy','false');}catch(error){if(n!==request)return;$('load-status').textContent=error.message+' No previous trial is being shown.';$('retry').hidden=false;}}
function render(){if(!current)return;const d=current.data,c=condition(),p=policy(),mask=d.observed[c],prediction=d.logits[c][p].map(v=>25*sigmoid(v)),interp=d.logits[c][1].map(v=>25*sigmoid(v));const events=[...new Set(d.design.flatMap((_,i)=>d.design[i].some(v=>v!==0)&&(!i||d.design[i-1].every(v=>v===0))?[i]:[]))];$('case-title').textContent=`${d.source} / neuron ${d.neuron+1} / trial ${d.trial} / seed ${d.seed}`;
 $('reference-warning').textContent=p===5?'Full-observation reference: this policy sees the hidden targets. It is not feasible when those observations are missing.':p===4?'Higher-compute reference: 1,000 iterations. More iterations did not improve the aggregate hidden-bin result.':'Known event support is supplied. The first 40 bins remain observed.';
 const counts=d.y.map(v=>25*v),observed=counts.map((v,i)=>mask[i]||$('reveal').checked?v:null);
 $('trace').innerHTML=svgChart([{values:observed,color:'var(--signal)'},{values:interp,color:'var(--control)',dash:true},{values:prediction,color:'var(--accent)',width:2.7}],{mask,events,title:'Observed spike counts and saved expected-count predictions'});
 const m=d.metrics[c][p],control=d.metrics[c][1];$('metrics').innerHTML=`<div><strong>${m[0].toFixed(6)}</strong><br><span>Hidden-bin cross-entropy</span></div><div><strong>${m[1].toFixed(6)}</strong><br><span>Hidden-bin MSE · fractional counts</span></div><div><strong>${(m[0]-control[0]>=0?'+':'')+(m[0]-control[0]).toFixed(6)}</strong><br><span>CE minus interpolation · lower is better</span></div>`;
 $('residual').innerHTML=svgChart([{values:counts.map((v,i)=>mask[i]||$('reveal').checked?v-prediction[i]:null),color:'var(--signal)'}],{mask,signed:true,height:190,title:'Count residual: measured minus expected spikes, hidden targets shown only when revealed'});
 const active=d.active_columns.length,full=d.full_singular_values,sv=d.observed_singular_values[c],rank=sv.filter(v=>v>Math.max(...sv)*1e-8).length;
 $('rank').textContent=`Observed design rank ${rank} / ${active} active responses; full active rank ${d.full_active_rank}. Observed singular values: ${sv.map(v=>v.toFixed(5)).join(', ')}. Full: ${full.map(v=>v.toFixed(5)).join(', ')}. Given onsets are approximately bins 39 and/or 99; the first 40 bins are always visible. Small prediction error alone cannot certify identifiable amplitudes.`;
 if(d.coefficients){const coef=d.coefficients[c][p];$('components').innerHTML=svgChart(coef.map((v,k)=>({values:d.design.map(row=>row[k]*v),color:['var(--signal)','var(--accent)','var(--control)'][k]})),{signed:true,height:190,title:'Additive logit contributions reconstructed from the saved linear predictor'})+'<p class="small">Logit contributions, not separate spike rates. Least-squares decomposition of saved logits; not original saved amplitude values.</p>';}else $('components').textContent='Full active design is rank deficient; a unique component decomposition is not shown.';
}
compactChart.addEventListener('change',render);
const noteKey=()=>`observation-gap:${current.meta.sha256}`;
function loadNote(){undoNote=null;$('undo').disabled=true;try{$('note').value=localStorage.getItem(noteKey())||'';$('note-status').textContent='Notes are local to this evidence case.';}catch{$('note').value='';$('note-status').textContent='Local storage is unavailable. You can still export a memo.';}}
function persist(){if(!current)return;try{localStorage.setItem(noteKey(),$('note').value);$('note-status').textContent='Note saved in this browser.';}catch{$('note-status').textContent='Could not save locally. Export your memo to keep it.';}}
function aggregate(){const kind=$('aggregate-kind').value,d=index.aggregate.datasets[kind],means=d.means[4].map(row=>row[0]),min=Math.min(...means)*.98,max=Math.max(...means)*1.015;let svg='<svg viewBox="0 0 800 270" role="img" aria-label="All six policy mean hidden-bin cross-entropies for 40% block gaps"><title>Hidden-bin cross-entropy; lower is better. Axis is truncated and values are labeled.</title>';means.forEach((v,i)=>{const y=25+i*39,w=(v-min)/(max-min)*420;svg+=`<text x="0" y="${y+12}">${esc(d.policies[i])}</text><rect x="200" y="${y}" width="${w}" height="19" fill="${i===0?'var(--accent)':i===1?'var(--control)':'var(--signal)'}"/><text x="${210+w}" y="${y+13}">${v.toFixed(6)}</text>`;});$('aggregate-chart').innerHTML=svg+'</svg>';
 $('aggregate-copy').textContent=`40% block gaps · ${d.equal_units} equal ${kind==='biological'?'file':'neuron'} means. Mask minus interpolation: ${d.primary_block40_masked_minus_interpolated.toFixed(8)}; descriptive 95% file/neuron-bootstrap interval [${d.descriptive_bootstrap_95.map(v=>v.toFixed(8)).join(', ')}]. ${d.masked_wins} wins, ${d.masked_losses} losses. ${kind==='biological'?'Baseline filling narrowly wins on the aggregate; masking is not best among all controls.':'The interval includes zero; this comparison remains uncertain.'} The axis is truncated; exact values are labeled. Full100 sees hidden targets. Seeds are averaged, not treated as biological replicates.`;
 let table='<table><caption>Saved aggregate means. CE = cross-entropy per 1-ms Bernoulli observation; MSE uses fractional counts.</caption><thead><tr><th>Gap</th><th>Policy</th><th>Hidden CE</th><th>Hidden MSE</th><th>Observed CE</th></tr></thead><tbody>';d.conditions.forEach((c,i)=>d.policies.forEach((p,j)=>table+=`<tr><td>${c}</td><td>${p}</td>${d.means[i][j].map(v=>`<td>${v.toFixed(7)}</td>`).join('')}</tr>`));$('all-results').innerHTML=table+'</tbody></table>';
}
const explanation=['Observe the recording. Supplied event onsets and baseline are held fixed.','Hide a stretch. These synthetic gaps remove evidence; they do not observe silence.','Mask the residual. Only observed bins contribute to this policy’s update. Interpolation instead treats filled values as observations.','Check the limit. When an event response is completely hidden, its amplitude may not be identifiable. Prediction is not mechanism recovery.'];
function stop(){clearInterval(timer);timer=null;$('play').textContent='Play explanation';}
const explanationLabels = ['Observed input', 'Synthetic missingness', 'Observed residual only', 'Identifiability limit'];

function explain() {
  const hidden = phase > 0;
  const points = Array.from({ length: 30 }, (_, i) => [25 + i * 22, 90 - 35 * Math.exp(-(((i - 13) / 4) ** 2))]);
  const label = explanationLabels[phase];
  const dots = points.map(([x, y], i) => {
    const color = hidden && i >= 11 && i <= 17 ? 'var(--line)' : 'var(--signal)';
    return `<circle cx="${x}" cy="${y}" r="4" fill="${color}"/>`;
  }).join('');
  const gap = hidden ? '<rect x="260" y="18" width="150" height="98" fill="var(--accent)" opacity=".15"/>' : '';
  const residual = phase === 2 ? '<path d="M260 15V115M410 15V115" stroke="var(--accent)" stroke-width="3"/>' : '';
  $('explain-figure').innerHTML =
    `<p class="explain-phase"><strong>${label}</strong><span>Step ${phase + 1} / ${explanationLabels.length}</span></p>
      <svg viewBox="0 0 720 124" role="img" aria-label="${esc(explanation[phase])}">
        <title>${esc(explanation[phase])}</title><line x1="25" x2="685" y1="110" y2="110" stroke="var(--line)"/>${gap}${dots}${residual}
      </svg>`;
  $('explain-text').textContent = explanation[phase];
}

$('step').onclick=()=>{stop();phase=(phase+1)%4;explain();};$('reset').onclick=()=>{stop();phase=0;explain();};$('play').onclick=()=>{if(timer){stop();return;}phase=0;explain();if(matchMedia('(prefers-reduced-motion: reduce)').matches){$('explain-text').textContent+=' Reduced motion: use Next step to continue.';return;}$('play').textContent='Pause';timer=setInterval(()=>{phase++;if(phase>3){phase=3;stop();}explain();},1500);};document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});new IntersectionObserver(entries=>{if(!entries[0].isIntersecting)stop();}).observe($('explanation'));matchMedia('(prefers-reduced-motion: reduce)').addEventListener('change',stop);
function bindControls(){
$('theme').onclick=()=>{document.body.classList.toggle('light');$('theme').textContent=document.body.classList.contains('light')?'Dark surface':'Light surface';};
$('save').onclick=persist;$('clear').onclick=()=>{if(!current)return;undoNote=$('note').value;$('note').value='';persist();$('undo').disabled=false;};$('undo').onclick=()=>{if(undoNote===null)return;$('note').value=undoNote;undoNote=null;persist();$('undo').disabled=true;};
$('export').onclick=()=>{if(!current)return;const d=current.data,c=condition(),p=policy(),memo={application:'Observation Gap',case:current.meta,source_input_sha256:d.input_sha256,saved_prediction_sha256:d.result_sha256,condition:index.conditions[c],policy:index.policies[p],metrics:d.metrics[c][p],note:$('note').value,units:['hidden Bernoulli cross-entropy','hidden fractional-count MSE','observed cross-entropy'],limitations:'Known support; artificial missingness; no causal interpretation; full100 sees hidden targets.'};const url=URL.createObjectURL(new Blob([JSON.stringify(memo,null,2)+'\n'],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=`observation-gap-${d.id}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);$('note-status').textContent='Evidence memo download requested.';};
for(const id of ['kind','source','neuron','trial','seed'])$(id).addEventListener('change',()=>cascade(id==='kind'?true:id));for(const id of ['fraction','policy','reveal'])$(id).addEventListener('change',render);document.querySelectorAll('[name=shape]').forEach(el=>el.addEventListener('change',render));$('aggregate-kind').onchange=()=>{if(index)aggregate();};
}

async function boot(){const n=++request;$('retry').hidden=true;$('desk').hidden=true;try{const r=await fetch('data.sha256',{cache:'no-store'});if(!r.ok)throw Error(`Could not load evidence checksum (HTTP ${r.status}).`);const expected=(await r.text()).trim();if(!/^[a-f0-9]{64}$/.test(expected))throw Error('Invalid evidence checksum.');const data=await verified('data.json',expected);if(n!==request)return;index=data;$('desk').hidden=false;$('sample-rule').textContent=index.sample_rule;aggregate();cascade(true);}catch(error){if(n!==request)return;$('load-status').textContent=error.message;$('retry').hidden=false;}}
function start(){bindControls();$('retry').onclick=()=>index?loadCase():boot();explain();boot();}
document.addEventListener('study:restore',()=>{stop();start();});start();
