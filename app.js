'use strict';
const $=id=>document.getElementById(id);
const names=['Camiseta','Pantalón','Jersey','Vestido','Abrigo','Sandalia','Camisa','Zapatilla','Bolso','Botín'];
const short=['Camis.','Pant.','Jersey','Vest.','Abrigo','Sand.','Camisa','Zapat.','Bolso','Botín'];
const fmt=n=>Number(n).toLocaleString('es-ES');
const pct=n=>Number.isFinite(n)?(n*100).toLocaleString('es-ES',{maximumFractionDigits:1,minimumFractionDigits:1})+' %':'—';
const dec=n=>Number.isFinite(n)?n.toLocaleString('es-ES',{maximumFractionDigits:3,minimumFractionDigits:3}):'—';
const say=(id,s)=>$(id).textContent=s;
const show=(id,b)=>$(id).hidden=!b;
const base='https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/';
const fallback='https://storage.googleapis.com/tensorflow/tf-keras-datasets/';
let data=null, loading=false, training=false, evaluating=false, stopped=false, page=0;
let model=null, optim=null, modelConfig=null, trained=false, history=[], attempts=[], epochTotal=8, configLayers=Array.from({length:5},()=>({units:null,activation:''}));
const activationNames={relu:'ReLU',sigmoid:'Sigmoide',tanh:'Tanh',linear:'Lineal',softmax:'Softmax'};
const DEFAULTS=Object.freeze({optimizer:'sgd',rate:0.01,batch:64});
let configChecked=false;
let trainOrder=null, valOrder=null, pixelIndex=0, px=14,py=14,testIndex=0, matrixGroups=null, activeCell=null, activePosition=0;
const nav=[...document.querySelectorAll('[data-step]')], pages=[...document.querySelectorAll('[data-page]')];
const cfgIds=['trainSize','layerCount','outputUnits','outputActivation','epochs'];
function fail(message){say('globalError',message);show('globalError',true)}
function clearError(){show('globalError',false)}
function locked(){return loading||training||evaluating}
function updateNav(){
  nav.forEach((b,i)=>{
    b.disabled=locked()||(i>0&&!data)||(i===4&&!trained);
    if(i===page)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current');
  });
  $('prev').disabled=locked()||page===0;
  $('next').disabled=locked()||page===4||(page===0&&!data)||(page===3&&!trained);
  $('next').hidden=page===4;
  say('footerHint',loading?'Cargando los datos…':training?'Entrenamiento en curso…':evaluating?'Evaluación en curso…':page===0&&!data?'Carga los datos para continuar.':page===3&&!trained?'Entrena al menos una época para continuar.':page===4?'Práctica completada. Puedes volver a experimentar.':'');
}
function goto(i){
  if(i<0||i>4||locked()||(i>0&&!data)||(i===4&&!trained))return;
  if(i>=3&&!validateConfig()){if(page!==2)goto(2);validateConfig(true);return}
  clearError();page=i;pages.forEach((s,k)=>s.hidden=i!==k);
  say('stepLabel','PASO '+(i+1)+' DE 5');$('stepProgress').style.width=(i+1)*20+'%';
  if(i===1)renderPixel();
  if(i===2)renderNetwork();
  if(i===3)renderTrainConfig();
  if(i===4)predict();
  updateNav();
  window.scrollTo({top:0,behavior:'instant'});
  const h=pages[i].querySelector('h1');h.tabIndex=-1;h.focus({preventScroll:true});
}
nav.forEach((b,i)=>b.addEventListener('click',()=>goto(i)));
$('prev').onclick=()=>goto(page-1);$('next').onclick=()=>goto(page+1);
function randomIndex(n){return Math.floor(Math.random()*n)}
function shuffled(start,end,seed){
  const a=Array.from({length:end-start},(_,i)=>start+i);
  let x=seed>>>0;
  for(let i=a.length-1;i>0;i--){x=(Math.imul(1664525,x)+1013904223)>>>0;const j=x%(i+1);[a[i],a[j]]=[a[j],a[i]]}
  return a;
}
async function downloadFile(name){
  let last;
  for(const root of [base,fallback]){
    try{
      const r=await fetch(root+name);
      if(!r.ok)throw new Error('HTTP '+r.status);
      const bytes=new Uint8Array(await r.arrayBuffer());
      if(bytes[0]===31&&bytes[1]===139){
        if(!('DecompressionStream' in window))throw new Error('El navegador no admite descompresión gzip.');
        const s=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
        return new Uint8Array(await new Response(s).arrayBuffer());
      }
      return bytes;
    }catch(e){last=e}
  }
  throw new Error('No se pudo descargar '+name+' ('+last.message+'). Comprueba la conexión o prueba otro navegador.');
}
function parseImages(bytes,count){
  const d=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  if(bytes.length!==16+count*784||d.getUint32(0)!==2051||d.getUint32(4)!==count||d.getUint32(8)!==28||d.getUint32(12)!==28)throw new Error('Formato de imágenes inesperado.');
  return bytes.subarray(16);
}
function parseLabels(bytes,count){
  const d=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  if(bytes.length!==8+count||d.getUint32(0)!==2049||d.getUint32(4)!==count)throw new Error('Formato de etiquetas inesperado.');
  const labels=bytes.subarray(8);
  if(labels.some(x=>x>9))throw new Error('Etiquetas no válidas.');
  return labels;
}
async function load(){
  if(loading||data)return;
  loading=true;clearError();$('load').disabled=true;updateNav();
  say('dataStatus','Descargando los cuatro archivos originales de Fashion-MNIST…');
  try{
    const files=['train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz','t10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz'];
    let done=0;
    const raw=await Promise.all(files.map(async f=>{const v=await downloadFile(f);say('dataStatus','Archivos recibidos: '+(++done)+' de 4.');return v}));
    const trainImages=parseImages(raw[0],60000),trainLabels=parseLabels(raw[1],60000);
    const testImages=parseImages(raw[2],10000),testLabels=parseLabels(raw[3],10000);
    trainOrder=shuffled(5000,60000,31);valOrder=shuffled(0,5000,71);
    const groups=Array.from({length:10},()=>[]);
    for(let i=5000;i<60000;i++)groups[trainLabels[i]].push(i);
    data={trainImages,trainLabels,testImages,testLabels,groups};
    pixelIndex=trainOrder[0];testIndex=randomIndex(10000);
    renderGallery();
    say('dataStatus','70.000 imágenes reales cargadas y verificadas. Selecciona una prenda para ver sus píxeles.');
    say('load','Datos cargados');show('shuffle',true);
  }catch(e){data=null;say('dataStatus','No se han podido cargar los datos. Puedes reintentar.');fail(e.message)}
  finally{loading=false;$('load').disabled=!!data;updateNav()}
}
$('load').onclick=load;
function pixels(kind,i){return data[kind+'Images'].subarray(i*784,(i+1)*784)}
function paint(canvas,bytes,grid=false){
  const ctx=canvas.getContext('2d'),size=canvas.width/28;
  for(let y=0;y<28;y++)for(let x=0;x<28;x++){const v=bytes[y*28+x];ctx.fillStyle='rgb('+v+','+v+','+v+')';ctx.fillRect(x*size,y*size,size,size)}
  if(grid){
    ctx.beginPath();ctx.strokeStyle='rgba(120,156,160,.35)';ctx.lineWidth=.6;
    for(let i=1;i<28;i++){ctx.moveTo(i*size,0);ctx.lineTo(i*size,canvas.height);ctx.moveTo(0,i*size);ctx.lineTo(canvas.width,i*size)}ctx.stroke();
    ctx.strokeStyle='#5bffce';ctx.lineWidth=2;ctx.strokeRect(px*size+1,py*size+1,size-2,size-2);
  }
}
function renderGallery(){
  const box=$('gallery');box.replaceChildren();
  data.groups.forEach((g,k)=>{
    const i=g[randomIndex(g.length)];
    const b=document.createElement('button');b.className='sample';b.type='button';
    b.setAttribute('aria-label','Explorar '+names[k]);
    const c=document.createElement('canvas');c.width=c.height=112;c.setAttribute('aria-hidden','true');paint(c,pixels('train',i));
    const label=document.createElement('span');label.textContent=names[k];b.append(c,label);b.onclick=()=>{pixelIndex=i;px=py=14;goto(1)};box.append(b);
  });
}
$('shuffle').onclick=renderGallery;
$('nextPixel').onclick=()=>{pixelIndex=trainOrder[randomIndex(trainOrder.length)];px=py=14;renderPixel()};
function renderPixel(){
  if(!data)return;
  const bytes=pixels('train',pixelIndex),norm=$('normalize').checked;
  paint($('pixelCanvas'),bytes,true);
  say('pixelLabel','Etiqueta: '+names[data.trainLabels[pixelIndex]]);
  say('pixelCoord','Fila '+(py+1)+' · columna '+(px+1)+' · posición '+(py*28+px+1)+' de 784');
  const v=bytes[py*28+px];say('pixelValue',norm?dec(v/255):v);
  say('pixelFormula',norm?v+' ÷ 255 = '+dec(v/255):'Intensidad original de 0 a 255');
  say('scaleMax','Blanco · '+(norm?1:255));
  const flat=$('flat');flat.replaceChildren();
  const from=Math.max(0,Math.min(778,py*28+px-2));
  const before=document.createElement('span');before.textContent=from?'…':'[';flat.append(before);
  for(let i=from;i<from+6;i++){
    const s=document.createElement('span');s.textContent=norm?dec(bytes[i]/255):bytes[i];s.title='Posición '+(i+1);
    if(i===py*28+px){s.style.background='#e0f4ee';s.style.borderColor='#106d69';s.style.fontWeight='bold'}flat.append(s)
  }
  const after=document.createElement('span');after.textContent=from+6<784?'…':']';flat.append(after);
}
$('normalize').onchange=renderPixel;
$('pixelCanvas').addEventListener('pointerdown',e=>{
  const r=e.currentTarget.getBoundingClientRect();
  px=Math.max(0,Math.min(27,Math.floor((e.clientX-r.left)/r.width*28)));
  py=Math.max(0,Math.min(27,Math.floor((e.clientY-r.top)/r.height*28)));renderPixel();
});
$('pixelCanvas').addEventListener('keydown',e=>{
  const dir={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
  if(!dir)return;e.preventDefault();px=Math.max(0,Math.min(27,px+dir[0]));py=Math.max(0,Math.min(27,py+dir[1]));renderPixel()
});
function units(){
  const box=$('units');box.replaceChildren();
  for(let i=0;i<+$('layerCount').value;i++){
    const row=document.createElement('div');row.className='layer-card';
    const heading=document.createElement('div');heading.className='layer-heading';
    const index=document.createElement('span');index.className='layer-index';index.textContent=String(i+1).padStart(2,'0');
    const title=document.createElement('h3');title.textContent='Capa oculta '+(i+1);heading.append(index,title);
    const fields=document.createElement('div');fields.className='layer-fields';
    const neuronLabel=document.createElement('label');neuronLabel.textContent='Neuronas';
    const n=document.createElement('select');n.id='units-'+i;n.setAttribute('aria-label','Neuronas de la capa '+(i+1));
    n.required=true;const nPlaceholder=new Option('Seleccionar…','');nPlaceholder.disabled=true;n.add(nPlaceholder);
    [8,16,32,64,128,256,300,512].forEach(v=>n.add(new Option(v,v)));
    n.value=configLayers[i].units??'';n.onchange=()=>{configLayers[i].units=n.value?+n.value:null;changed()};
    const nError=document.createElement('small');nError.className='field-error';nError.id='units-error-'+i;nError.hidden=true;
    neuronLabel.append(n,nError);
    const activationLabel=document.createElement('label');activationLabel.textContent='Función de activación';
    const a=document.createElement('select');a.id='activation-'+i;a.setAttribute('aria-label','Activación de la capa '+(i+1));
    a.required=true;const aPlaceholder=new Option('Seleccionar…','');aPlaceholder.disabled=true;a.add(aPlaceholder);
    Object.entries(activationNames).forEach(([value,label])=>a.add(new Option(label,value)));
    a.value=configLayers[i].activation;a.onchange=()=>{configLayers[i].activation=a.value;changed()};
    const error=document.createElement('small');error.className='field-error';error.id='activation-error-'+i;error.hidden=true;
    activationLabel.append(a,error);fields.append(neuronLabel,activationLabel);row.append(heading,fields);box.append(row);
  }
}
function config(){
  const size=+$('trainSize').value;
  return {size,val:size===55000?5000:1000,layers:configLayers.slice(0,+$('layerCount').value).map(layer=>({...layer})),outputUnits:$('outputUnits').value?+$('outputUnits').value:null,outputActivation:$('outputActivation').value,epochs:+$('epochs').value,...DEFAULTS};
}
function configErrors(c){
  const errors=[];
  if(!Number.isInteger(c.epochs)||c.epochs<1||c.epochs>15)errors.push({field:'epochs',message:'Selecciona entre 1 y 15 épocas.'});
  c.layers.forEach((layer,i)=>{
    if(![8,16,32,64,128,256,300,512].includes(layer.units))errors.push({field:'units-'+i,error:'units-error-'+i,message:'Selecciona el número de neuronas de esta capa.'});
    if(!layer.activation)errors.push({field:'activation-'+i,error:'activation-error-'+i,message:'Selecciona una función de activación.'});
    else if(!['relu','sigmoid','tanh','linear'].includes(layer.activation))errors.push({field:'activation-'+i,error:'activation-error-'+i,message:'En esta práctica utiliza ReLU, Sigmoide, Tanh o Lineal en las capas ocultas. Reserva Softmax para la salida.'});
  });
  if(c.outputUnits===null)errors.push({field:'outputUnits',error:'outputUnitsError',message:'Selecciona el número de neuronas de salida.'});
  else if(c.outputUnits!==10)errors.push({field:'outputUnits',error:'outputUnitsError',message:'La salida debe tener 10 neuronas, una por cada categoría de ropa.'});
  if(!c.outputActivation)errors.push({field:'outputActivation',error:'outputError',message:'Selecciona una función de activación para la salida.'});
  else if(c.outputActivation!=='softmax')errors.push({field:'outputActivation',error:'outputError',message:'Selecciona Softmax: necesitamos diez probabilidades que sumen 1 para una clasificación multiclase.'});
  return errors;
}
function validateConfig(display=false){
  const errors=configErrors(config());
  if(display)configChecked=true;
  if(configChecked){
    const fields=[...Array.from({length:+$('layerCount').value},(_,i)=>[['units-'+i,'units-error-'+i],['activation-'+i,'activation-error-'+i]]).flat(),['outputUnits','outputUnitsError'],['outputActivation','outputError'],['epochs',null]];
    fields.forEach(([field,error])=>{
      const issue=errors.find(e=>e.field===field),el=$(field);
      if(issue){el.setAttribute('aria-invalid','true');if(error)el.setAttribute('aria-describedby',error)}else{el.removeAttribute('aria-invalid');el.removeAttribute('aria-describedby')}
      if(error){say(error,issue?issue.message:'');show(error,!!issue)}
    });
    say('configError',errors.length?'Completa los campos pendientes y corrige los errores señalados antes de continuar.':'');
    show('configError',errors.length>0);
    if(display&&errors.length){const first=$(errors[0].field);first.focus();first.scrollIntoView({block:'center',behavior:'instant'})}
  }
  return errors.length===0;
}
function same(a,b){return JSON.stringify(a)===JSON.stringify(b)}
function describe(c){return fmt(c.size)+' imágenes · '+c.layers.map(l=>(l.units??'?')+' '+(activationNames[l.activation]??'pendiente')).join(' / ')+' · '+(c.outputUnits??'?')+' '+(activationNames[c.outputActivation]??'pendiente')}
function countParams(c){
  const a=[784,...c.layers.map(l=>l.units),c.outputUnits];
  if(a.some(n=>!Number.isInteger(n)||n<=0))return null;
  return a.slice(1).reduce((s,n,i)=>s+(a[i]+1)*n,0)
}
function renderSplit(c=config()){
  say('trainSplitCount',fmt(c.size));say('valSplitCount',fmt(c.val));
}
function svgElement(tag,attrs,text){
  const node=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
  if(text!==undefined)node.textContent=text;return node
}
function renderNetwork(){
  const c=config(),params=countParams(c);say('epochValue',c.epochs);say('paramCount',params===null?'—':fmt(params));
  say('architecture','784 → '+c.layers.map(l=>l.units??'?').join(' → ')+' → '+(c.outputUnits??'?'));
  renderSplit(c);
  say('totalLayers',c.layers.length+' '+(c.layers.length===1?'oculta':'ocultas')+' + 1 de salida');
  say('splitSummary',fmt(c.size)+' entrenamiento · '+fmt(c.val)+' validación · 10.000 prueba (separados)');
  show('heavyWarning',c.size===55000||(params!==null&&params*c.size*c.epochs>12e9)||c.size*c.epochs>200000);
  const svg=$('network');svg.replaceChildren();
  const vals=[784,...c.layers.map(l=>l.units),c.outputUnits], cols=vals.map((n,i)=>{
    const k=n===null?1:i===0?7:Math.min(n,i===vals.length-1?10:7);
    return {x:65+i*590/(vals.length-1),ys:Array.from({length:k},(_,j)=>k===1?115:48+j*134/(k-1)),n};
  });
  cols.slice(0,-1).forEach((a,i)=>{if(a.n===null||cols[i+1].n===null)return;a.ys.forEach(y=>cols[i+1].ys.forEach(z=>svg.append(svgElement('line',{x1:a.x,y1:y,x2:cols[i+1].x,y2:z,stroke:'#a6b4c0','stroke-opacity':.32,'stroke-width':.8}))));});
  cols.forEach((col,i)=>{
    const input=i===0,output=i===cols.length-1;
    if(col.n===null){
      svg.append(svgElement('circle',{cx:col.x,cy:115,r:16,fill:'#f8fafb',stroke:'#94a5b6','stroke-width':1.5,'stroke-dasharray':'4 3'}));
      svg.append(svgElement('text',{x:col.x,y:120,'text-anchor':'middle','font-size':15},'?'));
    }else col.ys.forEach(y=>svg.append(svgElement('circle',{cx:col.x,cy:y,r:output?6:8,fill:input?'#94a5b6':output?'#106d69':'#7868ba',stroke:'#fff','stroke-width':1.3})));
    svg.append(svgElement('text',{x:col.x,y:19,'text-anchor':'middle','font-size':15,'font-weight':650},input?'Entrada':output?'Salida':'Capa '+i));
    svg.append(svgElement('text',{x:col.x,y:209,'text-anchor':'middle','font-size':16,'font-weight':700},col.n===null?'—':fmt(col.n)));
    svg.append(svgElement('text',{x:col.x,y:228,'text-anchor':'middle','font-size':12},input?'píxeles':(activationNames[output?c.outputActivation:c.layers[i-1].activation]??'Pendiente')));
  });
}
function disposeModel(){
  if(model){model.dispose();model=null}
  if(optim){optim.dispose();optim=null}
  trained=false;modelConfig=null;
}
function clearEvaluation(){
  matrixGroups=null;activeCell=null;activePosition=0;
  show('evalResults',false);show('cellExample',false);show('nextError',false);$('evalProgress').value=0;
  say('evalStatus','Aún no se ha realizado la evaluación completa.');
  $('matrix').replaceChildren();say('matrixDetail','');
}
function resetMetrics(c){
  history=[];epochTotal=c.epochs;['currentEpoch','trainAcc','valAcc','valLoss'].forEach(id=>say(id,'—'));
  $('trainProgress').value=0;$('trainProgress').max=c.epochs;renderCharts();
}
function changed(){
  const c=config();if(modelConfig&&!same(c,modelConfig)){disposeModel();resetMetrics(c);clearEvaluation();say('trainStatus','Configuración modificada. Entrena un modelo nuevo.')}
  renderNetwork();renderTrainConfig();if(configChecked)validateConfig();updateNav();
}
cfgIds.forEach(id=>$(id).addEventListener(id==='epochs'?'input':'change',()=>{if(id==='layerCount'){for(let i=+$('layerCount').value;i<configLayers.length;i++)configLayers[i]={units:null,activation:''};units()}changed()}));
function renderTrainConfig(){const c=config();say('runConfig',describe(c)+' · '+c.epochs+' épocas · '+fmt(c.val)+' validación')}
function tensors(kind,ids,withLabels=true){
  const x=new Float32Array(ids.length*784),y=withLabels?new Float32Array(ids.length*10):null;
  const imgs=data[kind+'Images'],labs=data[kind+'Labels'];
  for(let r=0;r<ids.length;r++){
    const i=ids[r],offset=i*784;
    for(let p=0;p<784;p++)x[r*784+p]=imgs[offset+p]/255;
    if(y)y[r*10+labs[i]]=1;
  }
  return tf.tidy(()=>[tf.tensor2d(x,[ids.length,784]),y?tf.tensor2d(y,[ids.length,10]):null].filter(Boolean))
}
function makeModel(c){
  const net=tf.sequential();
  c.layers.forEach((layer,i)=>net.add(tf.layers.dense({units:layer.units,activation:layer.activation,...(i===0?{inputShape:[784]}:{})})));
  net.add(tf.layers.dense({units:c.outputUnits,activation:c.outputActivation}));
  const opt=tf.train.sgd(c.rate);
  net.compile({optimizer:opt,loss:'categoricalCrossentropy',metrics:['accuracy']});
  return [net,opt]
}
function drawChart(id,keys,isAcc){
  const svg=$(id);svg.replaceChildren();
  const left=48,right=385,top=13,bottom=205;
  const max=isAcc?1:Math.max(1,Math.ceil(Math.max(0,...history.flatMap(h=>keys.map(k=>h[k]).filter(Number.isFinite)))*2)/2);
  const X=i=>left+i*(right-left)/Math.max(1,epochTotal-1);
  const Y=v=>bottom-v/max*(bottom-top);
  for(let i=0;i<=4;i++){
    const v=max*i/4,y=Y(v);
    svg.append(svgElement('line',{x1:left,x2:right,y1:y,y2:y,stroke:'#e1e6ed'}));
    svg.append(svgElement('text',{x:left-7,y:y+4,'text-anchor':'end','font-size':11},isAcc?Math.round(v*100)+'%':Number(v.toFixed(2)).toLocaleString('es-ES')));
  }
  const ticks=[...new Set([1,Math.round(epochTotal/2),epochTotal].filter(n=>n>=1))];
  ticks.forEach(n=>svg.append(svgElement('text',{x:X(n-1),y:221,'text-anchor':'middle','font-size':11},n)));
  svg.append(svgElement('text',{x:(left+right)/2,y:237,'text-anchor':'middle','font-size':11},'Épocas'));
  if(!history.length){svg.append(svgElement('text',{x:(left+right)/2,y:110,'text-anchor':'middle','font-size':13},'Esperando entrenamiento'));return}
  keys.forEach((k,i)=>{
    const color=i===0?'#106d69':'#6252a3';
    const pts=history.map((h,j)=>({v:h[k],x:X(j)})).filter(p=>Number.isFinite(p.v));
    if(pts.length)svg.append(svgElement('polyline',{points:pts.map(p=>p.x+','+Y(p.v)).join(' '),fill:'none',stroke:color,'stroke-width':2.6,'stroke-linejoin':'round'}));
    pts.forEach(p=>svg.append(svgElement('circle',{cx:p.x,cy:Y(p.v),r:2.6,fill:color})));
  });
}
function renderCharts(){drawChart('accChart',['acc','valAcc'],true);drawChart('lossChart',['loss','valLoss'],false)}
function metric(logs,...keys){for(const k of keys){if(Number.isFinite(logs[k]))return logs[k]}return NaN}
function renderMetrics(){
  const h=history.at(-1);if(!h)return;
  say('currentEpoch',history.length+' / '+epochTotal);say('trainAcc',pct(h.acc));say('valAcc',pct(h.valAcc));say('valLoss',dec(h.valLoss));renderCharts();
}
function addAttempt(c){
  if(!history.length)return;
  attempts.unshift({c,epochs:history.length,h:history.at(-1)});attempts=attempts.slice(0,8);
  show('historyPanel',true);const body=$('history');body.replaceChildren();
  attempts.forEach(a=>{const row=body.insertRow();[describe(a.c),a.epochs,pct(a.h.acc),pct(a.h.valAcc),dec(a.h.valLoss)].forEach(v=>row.insertCell().textContent=v)});
}
async function train(){
  if(locked()||!data)return;
  if(!validateConfig()){goto(2);validateConfig(true);return}
  clearError();const c=config();training=true;stopped=false;disposeModel();clearEvaluation();resetMetrics(c);updateNav();
  $('start').disabled=true;$('stop').disabled=false;
  say('trainStatus','Preparando la red y los datos normalizados…');
  let tx,ty,vx,vy;
  try{
    if(!window.tf)throw new Error('TensorFlow.js no se ha cargado. Comprueba la conexión y recarga la página.');
    await tf.ready();await tf.nextFrame();
    if(stopped){say('trainStatus','Entrenamiento cancelado antes de empezar.');return}
    const tr=c.size===55000?Array.from({length:55000},(_,i)=>5000+i):trainOrder.slice(0,c.size);
    const va=c.val===5000?Array.from({length:5000},(_,i)=>i):valOrder.slice(0,c.val);
    [tx,ty]=tensors('train',tr);[vx,vy]=tensors('train',va);
    [model,optim]=makeModel(c);modelConfig=c;
    const batches=Math.ceil(c.size/c.batch);
    say('trainStatus','Época 1 de '+c.epochs+' · motor '+tf.getBackend()+'…');
    await model.fit(tx,ty,{epochs:c.epochs,batchSize:c.batch,shuffle:true,validationData:[vx,vy],yieldEvery:'batch',callbacks:{
      onBatchEnd:async(b)=>{
        if(stopped)model.stopTraining=true;
        $('trainProgress').value=Math.min(c.epochs,history.length+(b+1)/batches);
        if(b%5===0)say('trainStatus','Época '+(history.length+1)+' de '+c.epochs+' · lote '+(b+1)+' / '+batches);
      },
      onEpochEnd:async(e,logs)=>{
        if(stopped)return;
        const h={acc:metric(logs,'acc','accuracy'),valAcc:metric(logs,'val_acc','val_accuracy'),loss:metric(logs,'loss'),valLoss:metric(logs,'val_loss')};
        if(!Object.values(h).every(Number.isFinite))throw new Error('El entrenamiento produjo métricas no válidas. Prueba una tasa de aprendizaje menor.');
        history.push(h);renderMetrics();$('trainProgress').value=e+1;
        say('trainStatus','Época '+(e+1)+' de '+c.epochs+' completada.');
        await tf.nextFrame();
      }
    }});
    trained=history.length>0;
    if(!trained){disposeModel();say('trainStatus','Entrenamiento detenido antes de completar una época. Vuelve a empezar.')}
    else if(stopped){
      say('trainStatus','Entrenamiento detenido. Se conservan los pesos actuales, que pueden incluir una época parcial. Las curvas muestran solo épocas completas.');
      addAttempt(c)
    }else{say('trainStatus','Entrenamiento terminado. Ya puedes evaluar tu modelo.');addAttempt(c)}
  }catch(e){disposeModel();say('trainStatus','El entrenamiento no se completó.');fail(e.message+' Prueba con menos imágenes, capas o neuronas.')}
  finally{[tx,ty,vx,vy].forEach(t=>{if(t)t.dispose()});training=false;$('start').disabled=false;$('stop').disabled=true;updateNav()}
}
$('start').onclick=train;
$('stop').onclick=()=>{if(!training)return;stopped=true;if(model)model.stopTraining=true;$('stop').disabled=true;say('trainStatus','Deteniendo el entrenamiento…')};
function best(probs){let j=0;for(let i=1;i<10;i++)if(probs[i]>probs[j])j=i;return j}
function predict(){
  if(!trained||!model||!data)return;
  try{
    const probs=tf.tidy(()=>Array.from(model.predict(tf.tensor2d(Float32Array.from(pixels('test',testIndex),x=>x/255),[1,784])).dataSync()));
    const label=data.testLabels[testIndex],win=best(probs);
    paint($('testCanvas'),pixels('test',testIndex));$('testCanvas').setAttribute('aria-label','Imagen de prueba: '+names[label]);
    const result=$('testResult');result.replaceChildren();
    const a=document.createElement('div');a.textContent='Etiqueta real: '+names[label];
    const b=document.createElement('strong');b.textContent=(label===win?'✓ Acierto · ':'✕ Error · ')+names[win]+' ('+pct(probs[win])+')';b.style.color=label===win?'#106d69':'#9b4335';result.append(a,b);
    const box=$('probabilities');box.replaceChildren();
    names.forEach((n,i)=>{
      const row=document.createElement('div');row.className='prob-row'+(i===win?' winner':'');
      const name=document.createElement('span');name.textContent=n;
      const bar=document.createElement('div');bar.className='prob-track';
      const fill=document.createElement('div');fill.style.width=Math.max(0,Math.min(100,probs[i]*100))+'%';bar.append(fill);
      const p=document.createElement('span');p.textContent=pct(probs[i]);row.append(name,bar,p);box.append(row);
    });
  }catch(e){fail('No se pudo calcular la predicción: '+e.message)}
}
$('nextTest').onclick=()=>{testIndex=(testIndex+1+randomIndex(9999))%10000;predict()};
function renderMatrix(){
  const table=document.createElement('table');table.className='matrix-table';
  const caption=document.createElement('caption');caption.className='muted';caption.textContent='Predicción →';table.append(caption);
  const head=table.createTHead().insertRow();const corner=document.createElement('th');corner.textContent='Real ↓';head.append(corner);
  short.forEach((n,i)=>{const th=document.createElement('th');th.scope='col';th.title=names[i];th.textContent=n;head.append(th)});
  const body=table.createTBody();
  matrixGroups.forEach((row,i)=>{
    const tr=body.insertRow();const th=document.createElement('th');th.scope='row';th.textContent=names[i];tr.append(th);
    row.forEach((g,j)=>{
      const td=tr.insertCell(),b=document.createElement('button');b.textContent=fmt(g.length);b.disabled=!g.length;
      const a=Math.min(1,g.length/1000);
      b.style.backgroundColor=i===j?'rgba(16,109,105,'+(.07+a*.82)+')':'rgba(186,84,63,'+(.06+a*.83)+')';
      if(a>.65)b.style.color='white';
      b.setAttribute('aria-label',names[i]+' predicha como '+names[j]+': '+g.length+' imágenes');
      b.setAttribute('aria-pressed','false');b.onclick=()=>chooseCell(i,j,b);td.append(b);
    })
  });
  $('matrix').replaceChildren(table);
}
function chooseCell(i,j,button){
  if(evaluating)return;activeCell=[i,j];activePosition=0;
  $('matrix').querySelectorAll('button[aria-pressed=true]').forEach(b=>b.setAttribute('aria-pressed','false'));button.setAttribute('aria-pressed','true');
  showCell();
}
function showCell(){
  if(!activeCell||!matrixGroups)return;
  const [i,j]=activeCell,g=matrixGroups[i][j];if(!g.length)return;
  testIndex=g[activePosition%g.length];predict();
  paint($('cellCanvas'),pixels('test',testIndex));show('cellExample',true);
  say('matrixDetail',fmt(g.length)+' imágenes: '+names[i]+' → '+names[j]+'. Ejemplo '+(activePosition%g.length+1)+' de '+fmt(g.length)+'. Consulta las probabilidades en el panel superior.');
  say('nextError',i===j?'Ver otro acierto de esa celda':'Ver otro error de esa celda');show('nextError',g.length>1);
}
$('nextError').onclick=()=>{activePosition++;showCell()};
async function evaluate(){
  if(locked()||!trained||!model)return;
  clearError();evaluating=true;updateNav();$('evaluate').disabled=true;$('nextTest').disabled=true;
  clearEvaluation();say('evalStatus','Evaluando las 10.000 imágenes independientes…');
  const groups=Array.from({length:10},()=>Array.from({length:10},()=>[]));let correct=0;
  try{
    for(let start=0;start<10000;start+=256){
      const ids=Array.from({length:Math.min(256,10000-start)},(_,j)=>start+j);
      const [x]=tensors('test',ids,false);let p=null;
      try{
        p=tf.tidy(()=>model.predict(x).argMax(1));const preds=await p.data();
        ids.forEach((id,j)=>{const actual=data.testLabels[id],pred=preds[j];if(actual===pred)correct++;groups[actual][pred].push(id)})
      }finally{x.dispose();if(p)p.dispose()}
      $('evalProgress').value=start+ids.length;
      say('evalStatus',fmt(start+ids.length)+' / 10.000 imágenes evaluadas.');
      await tf.nextFrame();
    }
    matrixGroups=groups;say('testAcc',pct(correct/10000));say('correctCount',fmt(correct));say('wrongCount',fmt(10000-correct));
    renderMatrix();show('evalResults',true);say('evalStatus','Evaluación completada con tu modelo.');
  }catch(e){say('evalStatus','No se completó la evaluación. Puedes reintentar.');fail(e.message)}
  finally{evaluating=false;$('evaluate').disabled=false;$('nextTest').disabled=false;updateNav()}
}
$('evaluate').onclick=evaluate;
units();renderNetwork();renderTrainConfig();renderCharts();updateNav();
