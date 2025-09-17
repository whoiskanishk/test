

let selectedAlgorithm = 'svm';
let server = 'http://ec2-16-171-182-21.eu-north-1.compute.amazonaws.com:5001'; // change if needed
let lastRun = null;

async function uploadCSV(inputEl, logElId='log'){
  const f = inputEl.files?.[0];
  if(!f){ return log('Choose a CSV first', logElId); }
  const fd = new FormData();
  fd.append('file', f);
  log('Uploading...', logElId);
  const res = await axios.post(`${server}/upload`, fd);
  log(res.data.message, logElId);
}

async function preprocess(logElId='log'){
  log('Preprocessing (missing, scale, prune)...', logElId);
  const res = await axios.post(`${server}/preprocess`);
  log(res.data.message, logElId);
}

async function selectFeatures(k=20, logElId='log'){
  const res = await axios.post(`${server}/select_features`, {k});
  log(`Selected top ${res.data.k} features`, logElId);
  const ul = document.getElementById('topFeatures');
  if(ul){
    ul.innerHTML = '';
    res.data.features.forEach(f=>{
      const li=document.createElement('li'); li.textContent=f; ul.appendChild(li);
    });
  }
}

async function train(alg='svm', cv=0, logElId='log'){
  selectedAlgorithm = alg;
  log(`Training ${alg.toUpperCase()}...`, logElId);
  const res = await axios.post(`${server}/train`, {algorithm:alg, cv});
  lastRun = res.data.run_id;
  log(`Trained. AUC=${res.data.metrics.auc.toFixed(3)}`, logElId);
}

  function log(msg, id='log'){ const el=document.getElementById(id); if(el){ el.innerHTML += `&gt;&gt; ${msg}<br/>`; el.scrollTop = el.scrollHeight; } }

async function eevaluate(){
  let rocChart=null, featChart=null;
  try {
    const url = `${server}/evaluate?run_id=${encodeURIComponent(lastRun||'')}`;
    const res = await axios.get(url);
    if(!res.data || !res.data.metrics){
      log('No metrics in response. Did you run /train first?');
      return;
    }
    const m = res.data.metrics;

    const num = v => isFinite(+v) ? +v : 0;
    log(`Accuracy=${num(m.accuracy).toFixed(3)} Precision=${num(m.precision).toFixed(3)} Recall=${num(m.recall).toFixed(3)} F1=${num(m.f1).toFixed(3)} AUC=${num(m.auc).toFixed(3)}`);

    // --- ROC Curve ---
    const fpr = Array.isArray(m.fpr) ? m.fpr : null;
    const tpr = Array.isArray(m.tpr) ? m.tpr : null;
    if(rocChart) rocChart.destroy();
    const rocCanvas = document.getElementById('rocChart');
    if(rocCanvas && fpr && tpr && fpr.length === tpr.length && fpr.length > 1){
      rocChart = new Chart(rocCanvas.getContext('2d'), {
        type:'line',
        data:{
          datasets:[{
            label:'ROC Curve',
            data:fpr.map((x,i)=>({x:x, y:tpr[i]})),
            borderColor:'blue',
            fill:false,
            tension:0.3
          }]
        },
        options:{
          responsive:true,
          maintainAspectRatio:false,
          scales:{
            x:{ title:{display:true,text:'False Positive Rate'}, min:0, max:1 },
            y:{ title:{display:true,text:'True Positive Rate'}, min:0, max:1 }
          }
        }
      });
    } else {
      log('ROC not drawn (missing fpr/tpr).');
    }

    // --- Feature Importance ---
    const fi = res.data.feature_importance;
    if(featChart) featChart.destroy();
    const featCanvas = document.getElementById('featChart');
    if(featCanvas && fi && fi.names && fi.values && fi.names.length > 0){
      featChart = new Chart(featCanvas.getContext('2d'), {
        type:'bar',
        data:{ labels:fi.names, datasets:[{ label:'Importance', data:fi.values, backgroundColor:'orange' }] },
        options:{ indexAxis:'y', scales:{ x:{ min:0 } } }
      });
    } else {
      log('⚠️ Feature importance not available. Train with RF and CV=0 to get importances.');
    }

  } catch(err){
    const msg = err?.response?.data?.error || err.message;
    log(`Evaluate failed: ${msg}`);
    console.error(err);
  }
}

function log(msg, id='log'){
  const el=document.getElementById(id);
  if(!el) return;
  el.innerHTML += `&gt;&gt; ${msg}<br/>`;
  el.scrollTop=el.scrollHeight;
}
