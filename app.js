'use strict';
/* WAY:IN — student ML lab. No real school entrance images, plans or routes included.
 * Keep only school-approved public visitor guidance in the configuration below.
 * For public deployment, publish a verified model only with school authorization.
 */
const TF_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
const MN_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow-models/mobilenet@2.1.1/dist/mobilenet.min.js';
const EXTRACTOR = 'mobilenet-v2-alpha1-l2-square-v1';
const CLASSES = 4, EPOCHS = 60, MAX_SAMPLES = 100, HIDDEN_UNITS = 32;
const LOCAL_KEY = 'wayin-model-v1';
const DATA_DB = 'wayin-lab-v2';
let labDB = null, saveQueue = Promise.resolve();
let storageFailed = false;
// Optional: set to './wayin-model.json' only for an approved, separately validated model.
const PUBLISHED_MODEL_URL = '';
// Keys must match the exact class name and visit purpose (office / meeting / event).
// Example schema (not actual directions): { '출입구 A': { office: { title: '승인된 안내 제목', steps: ['승인된 방문 안내 문구'], source: '학교 승인 자료명' } } }
const APPROVED_GUIDE = {};

const $ = id => document.getElementById(id);
const video = $('video'), canvas = $('overlay'), ctx = canvas.getContext('2d');
const names = ['출입구 A','출입구 B','출입구 C','출입구 D'];
const data = Array.from({length:CLASSES},()=>[]);
let tf, extractor, initialization, featureSize = 0, model = null, modelMeta = null;
let target = 10, mode = 'collect', busy = false, stream = null, cameraRequest = 0;
let photoReady = false, live = false, timer = null, lastPrediction = null;
const say = message => $('status').textContent = message;
const percent = v => Number.isFinite(v) ? `${(v*100).toFixed(1)}%` : '—';
const total = () => data.reduce((n,a)=>n+a.length,0);
const activeNames = () => modelMeta?.names ?? names;
const sourceReady = () => photoReady || (!!stream && video.readyState >= 2 && video.videoWidth > 0);

function make(tag, props={}, parent) {
  const el = document.createElement(tag);
  for (const [key,value] of Object.entries(props)) {
    if (key==='text') el.textContent=value;
    else if(key==='class') el.className=value;
    else el.setAttribute(key,String(value));
  }
  if(parent) parent.append(el);
  return el;
}
function drawClasses(){
  for(let c=0;c<CLASSES;c++){
    const card=make('div',{class:'class-card'},$('classes'));
    const head=make('div',{class:'class-top'},card);
    make('span',{class:'class-letter',text:`CLASS ${String.fromCharCode(65+c)}`},head);
    const count=make('span',{class:'class-count'},head);
    make('strong',{id:`count${c}`,text:'0'},count);
    count.append(' / '); make('span',{id:`goal${c}`,text:String(target)},count);
    make('input',{id:`name${c}`,maxlength:24,value:names[c],'aria-label':`클래스 ${c+1} 이름`,autocomplete:'off'},card);
    const record=make('button',{id:`record${c}`,text:'현재 사진 기록'},card);
    const upload=make('button',{id:`upload${c}`,class:'secondary',text:'사진 여러 장 추가'},card);
    const remove=make('button',{id:`remove${c}`,class:'text-button',text:'마지막 기록 삭제'},card);
    const file=make('input',{id:`files${c}`,type:'file',accept:'image/*',multiple:'',hidden:''},card);
    $('name'+c).onchange=()=>{
      const value=$('name'+c).value.trim();
      if(!value || names.some((n,i)=>i!==c && n===value)){
        $('name'+c).value=names[c]; say('클래스 이름은 비어 있거나 중복될 수 없습니다.');return;
      }
      names[c]=value; refreshLabels(); controls(); void saveDataset();
    };
    record.onclick=()=>runExclusive(async()=>{
      if(!sourceReady())throw new Error('먼저 사진을 입력하세요.');
      if(data[c].length>=MAX_SAMPLES)throw new Error('클래스별 최대 100장입니다.');
      const f=await extract(getSource()); data[c].push(f); dataChanged(); await saveDataset(); say(`${names[c]}: ${data[c].length}장 기록 완료`);
    });
    upload.onclick=()=>file.click();
    file.onchange=()=>{const list=Array.from(file.files);file.value='';if(list.length)runExclusive(()=>addFiles(c,list));};
    remove.onclick=()=>{if(busy)return;data[c].pop();dataChanged();void saveDataset();say(`${names[c]} 마지막 기록을 삭제했습니다.`);controls();};
  }
}
function refreshLabels(){
  const labels=activeNames(); const current=$('confirmed').value;
  $('probs').replaceChildren(); $('confirmed').replaceChildren();
  make('option',{value:'',text:'직접 확인 후 선택'},$('confirmed'));
  labels.forEach((name,c)=>{
    const row=make('div',{class:'prob'},$('probs'));const label=make('label',{},row);
    make('span',{id:`label${c}`,text:name},label);make('output',{id:`p${c}`,text:'—'},label);
    make('meter',{id:`m${c}`,min:0,max:1,value:0,'aria-label':`${name} 분류 점수`},row);
    make('option',{value:String(c),text:name},$('confirmed'));
  });
  $('confirmed').value=labels[Number(current)] && current!=='' ? current : '';
  clearPrediction(); clearGuide();
}
function modelSummary(){
  if(!modelMeta)return '아직 학습된 모델이 없습니다.';
  const s=modelMeta.names.map((n,i)=>`${n} ${modelMeta.counts[i]}장`).join(' · ');
  const val=modelMeta.valAccuracy;
  return `${modelMeta.origin ?? '현재 모델'}: ${s} · 내부 검증 ${percent(val)}${modelMeta.dirty?' · 수집 데이터 변경: 재학습 전에는 반영되지 않음':''}`;
}
function controls(){
  $('start').disabled=busy||!!stream; $('stop').disabled=!stream; $('photo').disabled=busy;
  $('collectTab').disabled=busy;$('predictTab').disabled=busy;
  for(let c=0;c<CLASSES;c++){
    $('count'+c).textContent=data[c].length;$('goal'+c).textContent=target;
    $('name'+c).disabled=busy||total()>0;
    $('record'+c).disabled=busy||!sourceReady()||data[c].length>=MAX_SAMPLES;
    $('upload'+c).disabled=busy||data[c].length>=MAX_SAMPLES;
    $('remove'+c).disabled=busy||!data[c].length;
  }
  $('target').disabled=busy;[5,10,20].forEach(n=>$('goal'+n).disabled=busy);
  $('train').disabled=busy||data.some(d=>d.length<target);
  $('trainHelp').textContent=`각 클래스 ${target}장 이상 필요 · 현재 ${data.map(d=>d.length).join(' / ')}장`;
  $('resetData').disabled=busy||!total();$('resetModel').disabled=busy||(!model&&!hasLocal());
  $('predict').disabled=busy||!model||!sourceReady()||live;
  $('live').disabled=!live&&(busy||!stream||!model||!sourceReady());
  $('live').textContent=live?'실시간 예측 중지':'실시간 예측 시작';
  $('saveLocal').disabled=busy||!model;$('exportModel').disabled=busy||!model;
  $('loadLocal').disabled=busy||!hasLocal();$('importModel').disabled=busy;
  $('modelInfo').textContent=$('trainedCounts').textContent=modelSummary();
  $('guide').disabled=busy||$('confirmed').value===''||$('destination').value==='';
}
function hasLocal(){try{return !!localStorage.getItem(LOCAL_KEY);}catch{return false;}}
function changeTarget(value){const n=Number(value);if(!Number.isInteger(n)||n<3||n>100){$('target').value=target;say('목표는 3~100장 사이의 정수입니다.');return;}target=n;$('target').value=n;controls();void saveDataset();}
$('target').onchange=()=>changeTarget($('target').value);
[5,10,20].forEach(n=>$('goal'+n).onclick=()=>changeTarget(n));
function selectTab(next){
  mode=next;stopLive();
  for(const key of ['collect','predict']){
    const selected=key===mode;$(`${key}Panel`).hidden=!selected;
    $(`${key}Tab`).setAttribute('aria-selected',String(selected));$(`${key}Tab`).tabIndex=selected?0:-1;
  }
  controls();
}
for(const key of ['collect','predict']){
  $(key+'Tab').onclick=()=>selectTab(key);
  $(key+'Tab').onkeydown=e=>{if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)||busy)return;e.preventDefault();const next=e.key==='Home'?'collect':e.key==='End'?'predict':key==='collect'?'predict':'collect';selectTab(next);$(next+'Tab').focus();};
}
async function runExclusive(fn){
  if(busy)return;stopLive();busy=true;controls();
  try{await fn();}catch(e){say(`오류: ${e.message||e}`);}finally{busy=false;controls();}
}
function loadScript(url,globalName){
  return new Promise((resolve,reject)=>{
    if(window[globalName])return resolve(window[globalName]);
    const s=make('script',{src:url,crossorigin:'anonymous'},document.head);
    s.onload=()=>window[globalName]?resolve(window[globalName]):reject(new Error(`${globalName} 초기화 실패`));
    s.onerror=()=>{s.remove();reject(new Error('AI 라이브러리를 내려받지 못했습니다. 인터넷 연결을 확인하세요.'));};
  });
}
async function initialize(){
  if(extractor&&tf)return;
  if(initialization)return initialization;
  initialization=(async()=>{
    say('AI 이미지 특징 추출 모델을 준비합니다…');
    tf=await loadScript(TF_URL,'tf');
    try{await tf.setBackend('webgl');await tf.ready();}catch{await tf.setBackend('cpu');await tf.ready();}
    const mn=await loadScript(MN_URL,'mobilenet');
    extractor=await mn.load({version:2,alpha:1.0});
    const blank=make('canvas',{width:224,height:224});
    const t=extractor.infer(blank,true);featureSize=t.size;t.dispose();
    if(!featureSize)throw new Error('이미지 특징 크기를 확인하지 못했습니다.');
    if(data.some(rows=>rows.some(v=>v.length!==featureSize)))throw new Error('저장된 특징 데이터의 크기가 현재 모델과 다릅니다. 수집 데이터를 초기화한 뒤 다시 시도하세요.');
  })();
  try{await initialization;}catch(e){extractor=null;throw e;}finally{initialization=null;}
}
function fitImage(source,size){
  const w=source.videoWidth||source.naturalWidth||source.width,h=source.videoHeight||source.naturalHeight||source.height;
  if(!w||!h)throw new Error('사진의 크기를 읽을 수 없습니다.');
  const out=make('canvas',{width:size,height:size});const c=out.getContext('2d');
  c.fillStyle='#808080';c.fillRect(0,0,size,size);const scale=Math.min(size/w,size/h);
  c.drawImage(source,(size-w*scale)/2,(size-h*scale)/2,w*scale,h*scale);return out;
}
async function extract(source){
  // Capture a frame before awaiting network initialization, so the selected frame is retained.
  const image=fitImage(source,224);await initialize();
  const vec=tf.tidy(()=>{
    const f=extractor.infer(image,true).flatten();
    return Float32Array.from(f.div(f.norm().add(1e-8)).dataSync());
  });
  if(vec.length!==featureSize||!vec.every(Number.isFinite))throw new Error('이미지 특징을 추출하지 못했습니다.');
  return vec;
}
function getSource(){return photoReady?canvas:video;}
function showPhoto(img){
  const w=img.naturalWidth||img.width,h=img.naturalHeight||img.height;
  const scale=Math.min(1,1024/Math.max(w,h));canvas.width=Math.max(1,Math.round(w*scale));canvas.height=Math.max(1,Math.round(h*scale));ctx.drawImage(img,0,0,canvas.width,canvas.height);
  photoReady=true;video.hidden=true;canvas.hidden=false;$('emptyView').hidden=true;$('cue').textContent='사진 입력 완료';clearPrediction();clearGuide();controls();
}
async function readImage(file){
  if(file.size>30*1024*1024)throw new Error('사진 한 장은 30MB 이하여야 합니다.');
  const url=URL.createObjectURL(file);const img=new Image();
  try{await new Promise((resolve,reject)=>{img.onload=resolve;img.onerror=()=>reject(new Error('읽을 수 없는 이미지입니다. JPG 또는 PNG를 사용해 보세요.'));img.src=url;});return img;}
  finally{URL.revokeObjectURL(url);}
}
$('photo').onclick=()=>$('photoFile').click();
$('photoFile').onchange=()=>{const file=$('photoFile').files[0];$('photoFile').value='';if(file)runExclusive(async()=>{const img=await readImage(file);stopCamera();showPhoto(img);say('사진이 준비되었습니다. 학습 클래스에 기록하거나 방문객 모드에서 예측하세요.');});};
async function addFiles(c,files){
  let ok=0,failed=0;
  const list=files.slice(0,MAX_SAMPLES-data[c].length);
  for(let i=0;i<list.length;i++){
    say(`${names[c]} · 사진 ${i+1}/${list.length} 처리 중…`);
    let img;try{img=await readImage(list[i]);}catch{failed++;continue;}
    try{data[c].push(await extract(img));ok++;dataChanged();await saveDataset();}catch(e){failed++;if(!extractor)throw e;}
    controls();if(tf)await tf.nextFrame();
  }
  say(`${names[c]}: ${ok}장 추가${failed?` · ${failed}장 실패`:''}${files.length>list.length?' · 100장 제한 적용':''}`);
}
$('start').onclick=()=>runExclusive(async()=>{
  if(!window.isSecureContext||!navigator.mediaDevices?.getUserMedia)throw new Error('카메라는 HTTPS 또는 localhost에서 열어야 합니다. 사진 선택은 계속 사용할 수 있습니다.');
  const token=++cameraRequest;
  const acquired=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:640},height:{ideal:480}}});
  if(token!==cameraRequest||document.hidden){acquired.getTracks().forEach(t=>t.stop());return;}
  stream=acquired;photoReady=false;video.srcObject=stream;video.hidden=false;canvas.hidden=true;$('emptyView').hidden=true;
  try{await video.play();}catch(e){stopCamera();throw e;}
  if(token!==cameraRequest||!stream)return;
  stream.getVideoTracks().forEach(t=>t.onended=()=>stopCamera());
  $('cue').textContent='카메라 ON';clearPrediction();clearGuide();say('카메라가 준비되었습니다. 사진 기록 또는 예측을 선택하세요.');
});
function stopCamera(){
  cameraRequest++;stopLive();if(stream){const old=stream;stream=null;old.getTracks().forEach(t=>t.stop());}
  video.srcObject=null;video.hidden=true;
  canvas.hidden=!photoReady;$('emptyView').hidden=photoReady;$('cue').textContent=photoReady?'사진 입력 완료':'카메라 OFF';
  clearPrediction();clearGuide();controls();
}
video.addEventListener('loadeddata',controls);
$('stop').onclick=()=>{stopCamera();say('카메라를 껐습니다. 수집된 특징 데이터는 유지됩니다.');};
document.addEventListener('visibilitychange',()=>{if(document.hidden){stopCamera();}});
window.addEventListener('pagehide',stopCamera);
function dataChanged(){if(modelMeta)modelMeta.dirty=true;$('training').textContent='학습 데이터가 변경되었습니다. 다시 학습하면 반영됩니다.';}
$('resetData').onclick=()=>{if(busy||!confirm('수집한 특징 데이터를 삭제할까요? 현재 모델은 유지됩니다.'))return;data.forEach(a=>a.length=0);dataChanged();void saveDataset();controls();say('수집 데이터를 초기화했습니다.');};
function buildModel(dim){
  const m=tf.sequential();m.add(tf.layers.dense({inputShape:[dim],units:HIDDEN_UNITS,activation:'relu',kernelRegularizer:tf.regularizers.l2({l2:0.0001})}));
  m.add(tf.layers.dense({units:CLASSES,activation:'softmax'}));return m;
}
function splitData(){
  const train=[],val=[];
  data.forEach((rows,label)=>{
    const shuffled=rows.map(x=>({x,label}));tf.util.shuffle(shuffled);
    const n=Math.max(1,Math.round(shuffled.length*.2));val.push(...shuffled.slice(0,n));train.push(...shuffled.slice(n));
  });tf.util.shuffle(train);tf.util.shuffle(val);return {train,val};
}
function tensors(rows){
  const flat=new Float32Array(rows.length*featureSize);rows.forEach((r,i)=>flat.set(r.x,i*featureSize));
  const x=tf.tensor2d(flat,[rows.length,featureSize]);
  const y=tf.tidy(()=>tf.oneHot(tf.tensor1d(rows.map(r=>r.label),'int32'),CLASSES));return{x,y};
}
function evaluate(m,rows,x){return tf.tidy(()=>{const indices=m.predict(x).argMax(-1).dataSync();return rows.filter((r,i)=>r.label===indices[i]).length/rows.length;});}
$('train').onclick=()=>runExclusive(async()=>{
  if(data.some(d=>d.length<target))throw new Error('클래스별 목표 사진을 먼저 모으세요.');
  $('training').textContent='모델 학습 준비 중…';$('progress').value=0;await initialize();
  const {train,val}=splitData();const tr=tensors(train),va=tensors(val);let candidate=buildModel(featureSize);
  try{
    candidate.compile({optimizer:tf.train.adam(.003),loss:'categoricalCrossentropy',metrics:['accuracy']});
    await candidate.fit(tr.x,tr.y,{epochs:EPOCHS,batchSize:Math.min(8,train.length),shuffle:true,validationData:[va.x,va.y],yieldEvery:'batch',callbacks:{onEpochEnd:async(epoch,logs)=>{
      if(!Number.isFinite(logs.loss))throw new Error('학습 결과가 불안정합니다.');
      $('progress').value=epoch+1;$('trainAcc').textContent=percent(logs.acc??logs.accuracy);$('valAcc').textContent=percent(logs.val_acc??logs.val_accuracy);
      $('training').textContent=`${epoch+1} / ${EPOCHS}회 학습 중`;await tf.nextFrame();
    }}});
    const trainAccuracy=evaluate(candidate,train,tr.x),valAccuracy=evaluate(candidate,val,va.x);
    const meta={names:[...names],counts:data.map(d=>d.length),trainCount:train.length,valCount:val.length,trainAccuracy,valAccuracy,dim:featureSize,origin:'직접 학습한 모델',dirty:false};
    installModel(candidate,meta);candidate=null;
    $('training').textContent=`학습 완료 · 학습 ${train.length}장 / 검증 ${val.length}장`;
    selectTab('predict');say('학습 완료! 학습에 쓰지 않은 새 사진으로 예측을 시험하고 실제 표지판과 비교하세요.');
  }catch(e){$('training').textContent=`학습 실패: ${e.message}`;throw e;}
  finally{tr.x.dispose();tr.y.dispose();va.x.dispose();va.y.dispose();candidate?.dispose();}
});
function installModel(next,meta){
  model?.dispose();model=next;modelMeta=meta;refreshLabels();$('confirmed').value='';clearGuide();
  $('trainAcc').textContent=percent(meta.trainAccuracy);$('valAcc').textContent=percent(meta.valAccuracy);controls();
}
function clearPrediction(message='예측 대기 중'){
  lastPrediction=null;$('prediction').textContent=message;$('predictionNote').textContent='모델과 사진이 필요합니다.';$('locationHint').textContent='AI 예측은 참고용입니다. 실제 위치를 직접 확인해 주세요.';$('cameraPrediction').hidden=true;
  for(let c=0;c<CLASSES;c++){if($('p'+c)){$('p'+c).textContent='—';$('m'+c).value=0;}}
}
async function predictImage(){
  if(!model||!sourceReady())throw new Error('모델과 사진을 먼저 준비하세요.');
  const f=await extract(getSource());
  const probs=tf.tidy(()=>Array.from(model.predict(tf.tensor2d(f,[1,featureSize])).dataSync()));
  if(probs.length!==CLASSES||!probs.every(Number.isFinite))throw new Error('예측 결과가 올바르지 않습니다.');
  const sorted=probs.map((p,i)=>({p,i})).sort((a,b)=>b.p-a.p);
  const best=sorted[0];const uncertain=best.p<.70||best.p-sorted[1].p<.20;
  const label=activeNames()[best.i];lastPrediction=uncertain?null:best.i;
  probs.forEach((p,c)=>{$('p'+c).textContent=percent(p);$('m'+c).value=p;});
  $('prediction').textContent=uncertain?'인식 불확실':label;
  $('predictionNote').textContent=uncertain?'사진을 다시 입력하거나 현장 표지판을 확인하세요.':`최고 상대 점수 ${percent(best.p)} · 위치는 직접 확인해 주세요.`;
  $('cameraPrediction').textContent=uncertain?'인식 불확실':`${label} · ${percent(best.p)}`;$('cameraPrediction').hidden=false;
  $('locationHint').textContent=uncertain?'사진만으로 위치를 확정할 수 없습니다.':'AI 후보: '+label+' · 표지판으로 확인 후 선택하세요.';
}
$('predict').onclick=()=>runExclusive(async()=>{await predictImage();say('이미지 분류가 완료되었습니다. 실제 위치를 직접 확인하세요.');});
function stopLive(){live=false;clearTimeout(timer);timer=null;controls();}
async function liveTick(){
  if(!live||!stream||mode!=='predict')return;
  if(!busy){busy=true;controls();try{await predictImage();if(!live)clearPrediction();}catch(e){stopLive();say(`예측 실패: ${e.message}`);}finally{busy=false;controls();}}
  if(live)timer=setTimeout(liveTick,800);
}
$('live').onclick=()=>{if(live){stopLive();say('실시간 예측을 중지했습니다.');return;}if(!stream||!model||busy)return;live=true;controls();say('실시간 분류 중 · 위치는 반드시 직접 확인하세요.');liveTick();};
function clearGuide(){ $('guideResult').hidden=true; $('guideResult').replaceChildren(); }
$('confirmed').onchange=()=>{clearGuide();controls();};$('destination').onchange=()=>{clearGuide();controls();};
$('guide').onclick=()=>{
  const i=$('confirmed').value,dest=$('destination').value;if(i===''||!dest)return;
  const from=activeNames()[Number(i)], info=Object.hasOwn(APPROVED_GUIDE,from)?APPROVED_GUIDE[from][dest]:null;
  const box=$('guideResult');box.replaceChildren();box.hidden=false;
  if(info&&Array.isArray(info.steps)&&info.steps.length&&info.source){
    make('strong',{text:info.title||'방문 안내'},box);
    const list=make('ol',{},box);info.steps.forEach(s=>make('li',{text:s},list));make('p',{class:'note',text:`출처: ${info.source}`},box);
  }else{
    make('strong',{text:'공식 방문 안내 정보 미등록'},box);
    make('p',{text:'현재 선택에 해당하는 학교 승인 안내가 아직 없습니다. 학교 공식 안내 또는 현장 담당자의 안내를 이용하세요. 이 시제품은 실제 경로를 추측하지 않습니다.'},box);
  }
};
// Model persistence: store only four trained Dense weight arrays and metadata; never photos.
function packModel(){
  if(!model||!modelMeta)throw new Error('저장할 모델이 없습니다.');
  const weights=tf.tidy(()=>model.getWeights().map(t=>Array.from(t.dataSync())));
  const {names,counts,dim,trainCount,valCount,trainAccuracy,valAccuracy}=modelMeta;
  return JSON.stringify({format:'wayin-v1',extractor:EXTRACTOR,meta:{names,counts,dim,trainCount,valCount,trainAccuracy,valAccuracy},weights});
}
async function unpackModel(json,origin){
  if(typeof json!=='string'||json.length>8_000_000)throw new Error('지원하지 않는 모델 파일 크기입니다.');
  const obj=JSON.parse(json),m=obj?.meta;
  if(obj?.format!=='wayin-v1'||obj.extractor!==EXTRACTOR||!m||!Array.isArray(m.names)||m.names.length!==CLASSES||m.names.some(n=>typeof n!=='string'||!n.trim()||n.length>24)||new Set(m.names).size!==CLASSES||!Array.isArray(m.counts)||m.counts.length!==CLASSES||m.counts.some(n=>!Number.isInteger(n)||n<3||n>MAX_SAMPLES)||!Number.isInteger(m.dim)||m.dim<1||m.dim>4096||![m.trainCount,m.valCount].every(n=>Number.isInteger(n)&&n>0)||m.trainCount+m.valCount!==m.counts.reduce((a,b)=>a+b,0)||![m.trainAccuracy,m.valAccuracy].every(n=>Number.isFinite(n)&&n>=0&&n<=1))throw new Error('WAY:IN 모델 형식 또는 메타데이터가 올바르지 않습니다.');
  const shapes=[[m.dim,HIDDEN_UNITS],[HIDDEN_UNITS],[HIDDEN_UNITS,CLASSES],[CLASSES]];
  if(!Array.isArray(obj.weights)||obj.weights.length!==shapes.length||obj.weights.some((w,i)=>!Array.isArray(w)||w.length!==shapes[i].reduce((a,b)=>a*b,1)||!w.every(v=>Number.isFinite(v)&&Math.abs(v)<=1e6)))throw new Error('모델 가중치가 올바르지 않습니다.');
  await initialize();if(m.dim!==featureSize)throw new Error('모델 특징 크기가 현재 이미지 모델과 다릅니다.');
  const candidate=buildModel(featureSize);let tensors=[];
  try{tensors=obj.weights.map((w,i)=>tf.tensor(w,shapes[i]));candidate.setWeights(tensors);installModel(candidate,{...m,origin,dirty:false});}
  catch(e){if(model!==candidate)candidate.dispose();throw e;}finally{tensors.forEach(t=>t.dispose());}
}
$('saveLocal').onclick=()=>runExclusive(async()=>{localStorage.setItem(LOCAL_KEY,packModel());say('학습된 모델을 이 브라우저에 저장했습니다. 사진과 수집 데이터는 저장하지 않습니다.');});
$('loadLocal').onclick=()=>runExclusive(async()=>{const json=localStorage.getItem(LOCAL_KEY);if(!json)throw new Error('이 기기에 저장된 모델이 없습니다.');await unpackModel(json,'기기 저장 모델');selectTab('predict');say('기기 저장 모델을 불러왔습니다.');});
$('exportModel').onclick=()=>runExclusive(async()=>{
  const blob=new Blob([packModel()],{type:'application/json'});const url=URL.createObjectURL(blob);
  const a=make('a',{href:url,download:'wayin-model.json'},document.body);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),3000);say('모델 파일을 내보냈습니다. 승인 및 검증 후 공유하세요.');
});
$('importModel').onclick=()=>$('modelFile').click();
$('modelFile').onchange=()=>{const file=$('modelFile').files[0];$('modelFile').value='';if(file)runExclusive(async()=>{if(file.size>8_000_000)throw new Error('모델 파일이 너무 큽니다.');await unpackModel(await file.text(),'가져온 모델');selectTab('predict');say('모델을 불러왔습니다. 새 사진으로 검증하세요.');});};
$('resetModel').onclick=()=>{if(busy||!confirm('현재 모델과 기기에 저장된 모델을 삭제할까요? 수집 데이터는 유지합니다.'))return;model?.dispose();model=null;modelMeta=null;try{localStorage.removeItem(LOCAL_KEY);}catch{}$('trainAcc').textContent=$('valAcc').textContent='—';$('progress').value=0;$('training').textContent='모델 초기화 완료';refreshLabels();$('confirmed').value='';controls();say('모델을 초기화했습니다.');};
async function loadApprovedPublishedModel(){
  if(!PUBLISHED_MODEL_URL)return;
  await runExclusive(async()=>{const res=await fetch(PUBLISHED_MODEL_URL,{cache:'no-cache'});if(!res.ok)throw new Error('배포 모델을 불러올 수 없습니다.');await unpackModel(await res.text(),'배포 모델');selectTab('predict');say('배포된 모델을 불러왔습니다.');});
}
// Persistent local lab dataset. Only labeled feature vectors, names and settings are stored.
function storageStatus(message){$('datasetStatus').textContent=message;}
function openDatasetDB(){
  return new Promise((resolve,reject)=>{
    if(!window.indexedDB)return reject(new Error('IndexedDB를 지원하지 않는 브라우저입니다.'));
    const req=indexedDB.open(DATA_DB,1);
    req.onupgradeneeded=()=>req.result.createObjectStore('lab');
    req.onsuccess=()=>resolve(req.result);
    req.onerror=()=>reject(req.error||new Error('저장소를 열지 못했습니다.'));
    req.onblocked=()=>reject(new Error('다른 탭에서 저장소를 사용 중입니다.'));
  });
}
function readDataset(){return new Promise((resolve,reject)=>{
  const tx=labDB.transaction('lab','readonly'),req=tx.objectStore('lab').get('dataset');
  req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error);
});}
function writeDataset(snapshot){return new Promise((resolve,reject)=>{
  const tx=labDB.transaction('lab','readwrite');tx.objectStore('lab').put(snapshot,'dataset');
  tx.oncomplete=resolve;tx.onerror=()=>reject(tx.error);tx.onabort=()=>reject(tx.error||new Error('저장이 취소되었습니다.'));
});}
function saveDataset(){
  if(!labDB){storageStatus('자동 저장 불가 · 이 탭을 닫거나 새로고침하면 데이터가 사라질 수 있습니다.');return Promise.resolve();}
  const snapshot={version:1,extractor:EXTRACTOR,names:[...names],target,rows:data.map(a=>a.slice())};
  storageStatus('학습 데이터 저장 중…');
  saveQueue=saveQueue.then(()=>writeDataset(snapshot)).then(()=>{
    storageFailed=false;storageStatus(`자동 저장 완료 · ${snapshot.rows.reduce((n,a)=>n+a.length,0)}장 · 이 브라우저에 저장됨`);
  }).catch(()=>{storageFailed=true;storageStatus('자동 저장 실패 · 브라우저 저장 공간 및 권한을 확인하세요. 현재 탭의 데이터는 유지됩니다.');});
  return saveQueue;
}
async function restoreDataset(){
  labDB=await openDatasetDB();const saved=await readDataset();
  if(!saved){storageStatus('자동 저장 준비 완료 · 사진을 분류하면 이 브라우저에 저장됩니다.');return;}
  const valid=saved.version===1&&saved.extractor===EXTRACTOR&&Array.isArray(saved.names)&&saved.names.length===CLASSES&&saved.names.every(n=>typeof n==='string'&&n.trim()&&n.length<=24)&&new Set(saved.names).size===CLASSES&&Number.isInteger(saved.target)&&saved.target>=3&&saved.target<=100&&Array.isArray(saved.rows)&&saved.rows.length===CLASSES&&saved.rows.every(a=>Array.isArray(a)&&a.length<=MAX_SAMPLES&&a.every(v=>v instanceof Float32Array&&v.length>0&&v.length<=4096&&v.every(Number.isFinite)));
  if(!valid)throw new Error('이전 저장 데이터의 형식을 확인할 수 없습니다.');
  saved.names.forEach((n,i)=>{names[i]=n;$('name'+i).value=n;});
  saved.rows.forEach((a,i)=>{data[i].push(...a);});target=saved.target;$('target').value=target;
  refreshLabels();storageStatus(`자동 복원 완료 · ${total()}장 · 클래스 이름과 목표 포함`);
  say('이 브라우저에 저장된 라벨링 데이터를 불러왔습니다.');
}
async function boot(){
  drawClasses();refreshLabels();busy=true;controls();
  try{await restoreDataset();}catch(e){labDB=null;storageStatus(`자동 저장을 사용할 수 없습니다: ${e.message||e}. 현재 탭에서만 데이터가 유지됩니다.`);}
  finally{busy=false;controls();}
  if(PUBLISHED_MODEL_URL)loadApprovedPublishedModel();
}
boot();
