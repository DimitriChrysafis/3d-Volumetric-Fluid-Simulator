import { Camera } from '../camera.js?v=20261225d';
import { createAutoGovernor, isCameraMoving } from '../common.js?v=20261225d';
import { renderer } from './gpu.js?v=20261225d';
import { timeline } from './timeline.js?v=20261225d';

const {loader}=window;
const $=id=>document.getElementById(id);
const canvas=$('fluidCanvas'),query=new URLSearchParams(location.search),units=20;
const scene={
  waves:{data:'./data/',far:17.2,target:[8.2,1.4,2.6],tall:[1.58,2.5,.05]},
  dambreak:{data:{10:'./dam_10m/',82:'./dam/'}[query.get('size')]??'./dam_40m/',far:31,target:[13.6,3.2,3],tall:[1.42,4.6,.45]},
}[query.get('scene')];
const boot=window.__waveBoot;
delete window.__waveBoot;
let sceneId=boot?.activeId??(query.get('scene')==='waves'?'waves':'dambreak'+({10:'10',82:'82'}[query.get('size')]??'40'));
const coarse=()=>matchMedia('(pointer:coarse)').matches;
const isSmall=a=>!a?.limits||a.limits.maxBufferSize<536870912||a.limits.maxStorageBufferBindingSize<268435456;
let lowLimits=false,closing=false,lost=false,recovering=false,restarts=0,lastRestart=0;
const worker=boot?.worker??new Worker(new URL('./decode.js?v=20261225d',import.meta.url),{type:'module'});
const profile=query.get('profile')==='1';
const cache=new Map(),pending=new Set(),waiting=[];
const scales={'Auto':0,'1.0x':1,'0.75x':.75,'0.5x':.5};
const LEVELS=[1,.88,.75,.65,.55,.45];
const qsRaw=Number(query.get('scale'));
let useQs=query.has('scale')&&Number.isFinite(qsRaw)&&qsRaw>0;
const settings={
  scale:'Auto',time:0,speed:1,paused:query.get('play')==='0',
  camera:'orbit',fly:120,restart:()=>seek(0),view:home,
};
const gov=createAutoGovernor({count:LEVELS.length,slowNeed:2,holdMin:8});
let gpu,meta,failed=false,t=0,shown=-1,lastTime=0,warming,quality=1,frames=0,fps=0,since=0,manual=0,busy=false,scrub=false,goal,gen=0;
let line,gui={},moved=true,hint='',hintTimer,prefTimer,chunk0Gate,skyP,started=false,raf=0,idle=0,inFlight=0,needResize=false,wakeSkip=true,lastRW=0,lastRH=0;

let gateTimer,gateDone=false,pendingRestart=false;
function cancelBoot() {
  clearTimeout(gateTimer); clearTimeout(prefTimer);
  if(boot) {boot.dead=true;boot.chunk0Stop?.abort();}
  const fs=failShapes;onShapes=failShapes=null;fs?.(Error('cancelled'));
}
function stopRaf() {
  wakeSkip=true;
  if(!raf) return;
  cancelAnimationFrame(raf);
  raf=0;
}
function fail(e,{reload=false,trySmall=false}={}) {
  if(failed) return;
  failed=true; closing=true; stopRaf(); cancelBoot();
  skyP?.then(s=>s?.close?.(),()=>{}); skyP=null;
  worker.terminate();
  if(gpu) {try{gpu.dev.destroy();}catch{} gpu=null;}
  loader.hide();
  $('error-message').style.display='block';
  $('error-reason').textContent=e?.message??e;
  const rb=$('error-reload'),sm=$('error-small');
  if(rb) {rb.hidden=!reload;if(reload) rb.onclick=()=>location.reload();}
  if(sm) sm.hidden=!trySmall;
  console.error(e);
}
addEventListener('pagehide',e=>{stopRaf();if(!e.persisted) {failed=true;closing=true;cancelBoot();skyP?.then(s=>s?.close?.(),()=>{});skyP=null;worker.terminate();gpu?.dev.destroy();}});
async function asset(name) {
  const r=await fetch(new URL('./assets/'+name,import.meta.url));
  if(!r.ok) throw Error('Could not load '+name);
  return r;
}
let onMeta,failMeta,onShapes,failShapes;
let shapesMsg=new Promise((resolve,reject)=>{onShapes=resolve;failShapes=reject;});
shapesMsg.catch(()=>{});
const onMsg=data=>{
  if(data.part!==undefined) loader.got(data.part,data.got);
  else if(data.meta) {const r=onMeta;onMeta=failMeta=null;r?.(data.meta);}
  else if(data.shapes) {const r=onShapes;onShapes=failShapes=null;r?.(data);}
  else if('shapesError' in data) {const r=failShapes;onShapes=failShapes=null;r?.(Error(data.shapesError));}
  else if('error' in data) {if(data.gen!==undefined&&data.gen!==gen) return; if(failMeta) {const r=failMeta;onMeta=failMeta=null;r(Error(data.error||'Decode failed'));} else fail(Error(data.error||'Decode failed'));}
  else if(data.gen===gen) {pending.delete(data.k);cache.set(data.k,data);wake();}
};
worker.onmessage=({data})=>onMsg(data);
worker.onerror=()=>{const e=Error('Could not load decode.js');if(failMeta||failShapes) {const fm=failMeta,fs=failShapes;onMeta=failMeta=onShapes=failShapes=null;fm?.(e);fs?.(e);} else fail(e);};
if(boot) {for(const d of boot.msgs) onMsg(d); boot.msgs.length=0;}
const ready=(boot?boot.metaP:new Promise((resolve,reject)=>{onMeta=resolve;failMeta=reject;})).then(m=>{
  meta=m; meta.grain=128;
  seek(Number(query.get('t'))||0);
  if(pendingRestart) {pendingRestart=false;seek(0);}
  if(warming.k===warming.to) want(warming.k,false,false);
  else if(!boot?.chunk0P) worker.postMessage({preload:warming.k});
  return meta;
});
if(boot) {
  boot.shapesGzP.catch(e=>{const r=failShapes;onShapes=failShapes=null;r?.(e);});
  chunk0Gate=boot.chunk0P?Promise.race([
    boot.chunk0P.catch(()=>null),
    ready.then(m=>{
      if(gateDone||failed) return;
      if(!m.first) {boot.chunk0Stop?.abort();return;}
      return new Promise(r=>{gateTimer=setTimeout(()=>{if(!failed) {boot.chunk0Stop?.abort();worker.postMessage({chunk:-1,data:null});}r();},500);});
    },()=>{}),
  ]).finally(()=>{gateDone=true;clearTimeout(gateTimer);chunk0Gate=null;}):null;
} else {
  worker.postMessage({base:new URL(query.get('data')??new URL(scene.data,import.meta.url),location.href).href});
  worker.postMessage({shapes:new URL('./assets/shapes3.gz',import.meta.url).href});
}

const camera=new Camera(canvas),baseFov=.66;
let fov=baseFov,framed=true,lastAspect=innerWidth>0&&innerHeight>0?innerWidth/innerHeight:1.6;
const needLoop=()=>!settings.paused||scrub||!!warming||goal!==undefined||waiting.length>0||needResize||isCameraMoving(camera)||idle<106;
const wake=()=>{if(started&&!failed&&!lost&&!document.hidden&&!raf) raf=requestAnimationFrame(tick);};
const viewFov=()=>innerWidth>0&&innerHeight>0&&innerWidth<innerHeight?baseFov+.2*Math.min(1,(1-innerWidth/innerHeight)/.5):baseFov;
function home() {
  fov=viewFov();
  const a=innerWidth>0&&innerHeight>0?innerWidth/innerHeight:1.6,tall=a<1?Math.min(1,(1-a)/.5):0,k=Math.sqrt(tall);
  const far=a<1?((1.75+(scene.tall[0]-1.75)*k)/a)*(Math.tan(baseFov/2)/Math.tan(fov/2)):Math.max(1,1.75/a);
  camera.reset(canvas,scene.far*far*units,[scene.target[0]+scene.tall[2]*k,scene.target[1]+scene.tall[1]*tall,scene.target[2]].map(v=>v*units),fov,.5,-.1+.03*tall);
  framed=true; lastAspect=a; idle=0; wake();
}
function view(dt) {
  camera.update(dt);
  const m=camera._invView,eye=camera.position.map(v=>v/units);
  eye[1]=Math.max(.06,eye[1]);
  moved=camera.dirty;
  camera.dirty=false;
  return {eye,right:[m[0],m[1],m[2]],up:[m[4],m[5],m[6]],front:[-m[8],-m[9],-m[10]],fov};
}
function hud() {
  const fly=camera.mode==='fly',locked=fly&&camera.isLocked;
  canvas.classList.toggle('fly-unlocked',fly&&!locked);
  canvas.classList.toggle('fly-locked',locked);
  $('crosshair').style.display=locked?'block':'none';
  $('fly-speed').style.display=fly?'block':'none';
  $('fly-speed').textContent=`${camera.keys.fast?'Boost':'Fly'} ${(camera.getEffectiveFlySpeed()/units).toFixed(1)} m/s`+(locked?' · Esc unlock':'');
  $('fly-hint').style.display=fly&&!locked?'block':'none';
  $('fly-hint').textContent=hint||'Click canvas to immerse cursor · Arrows fly · Space/C up/down · Shift boost · Wheel speed · V orbit';
}
function setCamera(mode) {
  settings.camera=mode;
  camera.setMode(mode);
  if(mode==='orbit') home();
  gui.camera?.updateDisplay();
  hud();
  requestAnimationFrame(()=>camera.focusCanvas());
}
camera.onStateChange=()=>{
  if(camera.isLocked) hint='';
  settings.fly=Math.round(camera.flyBaseSpeed);
  gui.fly?.updateDisplay();
  hud();
  if(camera.dirty) {idle=0;wake();}
};
camera.onLockError=()=>{
  hint='Click canvas to immerse cursor (or drag to look) · Arrows fly · V orbit';
  hud();
  clearTimeout(hintTimer);
  hintTimer=setTimeout(()=>{hint='';hud();},3000);
};
home();
camera.setFlySpeed(settings.fly);
camera.dirty=false;
addEventListener('keydown',e=>{
  if(failed||e.repeat||e.metaKey||e.ctrlKey||e.altKey||e.target.matches?.('input[type=text],select')) return;
  if(e.code==='KeyP') setPaused(!settings.paused);
  if(e.code==='KeyV') setCamera(camera.mode==='fly'?'orbit':'fly');
  if(e.code==='KeyR') {if(meta) seek(0);else pendingRestart=true;}
});

function want(k,loaded=gpu?.has(k),prefetch=!settings.paused&&!scrub) {
  if(k<0||k>=meta.frames||cache.has(k)||pending.has(k)||loaded) return;
  pending.add(k);
  if(chunk0Gate&&(k===0||pending.has(0))) {const g=gen;chunk0Gate.then(()=>{if(!failed&&g===gen&&pending.has(k)) worker.postMessage({gen:g,frames:[k],prefetch});});}
  else worker.postMessage({gen,frames:[k],prefetch});
}
function resize() {
  if(innerWidth<1||innerHeight<1||!gpu) return;
  const a=innerWidth/innerHeight,nextFov=viewFov();
  if(Math.abs(a-lastAspect)>.15) {
    if(framed&&camera.mode==='orbit') home();
    else {lastAspect=a;if(nextFov!==fov) {fov=nextFov;camera.setProjection(canvas,fov);camera.recalculateView();}}
  }
  const fixed=useQs?Math.max(.25,Math.min(2,qsRaw)):scales[settings.scale];
  const isPhone=coarse()&&Math.min(innerWidth,innerHeight)<=500,mob=lowLimits||coarse();
  let full=Math.min(devicePixelRatio||1,2);
  if(mob&&full>1) full=Math.max(1,Math.min(full,Math.sqrt(((lowLimits||isPhone)?.85e6:1.6e6)/(innerWidth*innerHeight))));
  const cw=Math.max(1,Math.round(innerWidth*full)),ch=Math.max(1,Math.round(innerHeight*full));
  const changed=canvas.width!==cw||canvas.height!==ch;
  if(changed) {canvas.width=cw;canvas.height=ch;camera.setProjection(canvas,fov);}
  const budget=(lowLimits||isPhone)?.45e6:coarse()?1e6:3.4e6;
  const cap=fixed?1:Math.min(1,Math.sqrt(budget/(innerWidth*innerHeight*full*full)));
  const d=useQs?fixed:full*(fixed||quality*cap);
  const rw=Math.max(8,Math.round(innerWidth*d/8)*8),rh=Math.max(8,Math.round(innerHeight*d/8)*8);
  if(changed||rw!==lastRW||rh!==lastRH) {lastRW=rw;lastRH=rh;idle=0;}
  gpu.resize(rw,rh,cw,ch);
}
const duration=()=>(meta.frames-1)/meta.fps;
const frame=t=>Math.min(meta.frames-2,Math.floor(t*meta.fps));
function seek(v,lead=75) {
  goal=undefined;
  t=Math.min(duration(),Math.max(0,v));
  settings.time=t;
  gui.time?.updateDisplay();
  const k=frame(t);
  warming={k:Math.max(0,k-lead),from:Math.max(0,k-lead),to:k,start:true};
  gen++;
  cache.clear();
  pending.clear();
  idle=0; gov.reset(false); wake();
}
function drag(v) {scrub=true;goal=v;idle=0;wake();}
function release(v) {
  scrub=false;
  seek(v);
  camera.focusCanvas();
}
function setPaused(v) {
  settings.paused=v;
  gui.pause?.updateDisplay();
  gui.time?.updateDisplay();
  if(!v) {frames=0;since=performance.now();gov.reset(false);wake();}
  else if(busy) wake();
}
function applyAuto(next) {
  quality=LEVELS[next];
  needResize=true;
  wake();
}
function warm() {
  if(warming.start) {gpu.reset();warming.start=false;}
  for(let n=0;n<8&&warming.k<warming.to;n++) {
    for(let i=0;i<16;i++) if(warming.k+i<=warming.to+1) want(warming.k+i,false,!settings.paused&&!scrub);
    const f=cache.get(warming.k);
    if(!f) return false;
    gpu.load(f);
    gpu.warm(f.k,1/meta.fps,f);
    if(warming.k<warming.to-1) cache.delete(warming.k);
    warming.k++;
  }
  if(warming.k<warming.to) return false;
  shown=warming.to;
  warming=undefined;
  return true;
}
function loading(v) {
  if(v) {frames=0;since=lastTime;wakeSkip=true;gov.skipNext();}
  if(busy&&!v) since=performance.now();
  busy=v;
  if(!v) return;
  loader.show();
  const from=warming?warming.k:frame(t),to=Math.min(warming?warming.to+1:from+1,meta.frames-1),group=meta.group||30;
  for(let i=Math.floor(from/group);i*group<=to;i++) loader.need(i,meta.chunks[i]);
  if(warming) loader.fill((warming.k-warming.from)/(warming.to+1-warming.from));
}
function tick(now) {
  raf=0;
  if(failed||lost||!gpu||document.hidden) return;
  try {stepFrame(now);} catch(e) {console.error(e);onLost();}
}
function stepFrame(now) {
  if(needResize) {needResize=false;resize();}
  line?.(goal??t);
  if(goal!==undefined&&!warming) seek(goal,2);
  if(warming&&!warm()) {lastTime=now;loading(true);if(cache.has(warming.k)) wake();return;}
  if(manual&&!waiting.length) return;
  const playing=!settings.paused&&!scrub;
  if(!playing&&!waiting.length&&inFlight>0&&!camera.dirty) return;
  const rawDt=now-lastTime;
  lastTime=now;
  const dt=manual||(wakeSkip?1/60:Math.min(.1,rawDt/1000));
  wakeSkip=false;
  let step=0;
  const firstOnly=playing&&!manual&&t===0&&!gpu.has(1)&&!cache.has(1);
  if(playing&&!firstOnly) {
    step=dt*settings.speed;
    if(t+step>=duration()) {gpu.reset();t=shown=0;idle=0;}
  }
  const next=t+step,k=frame(next),needNext=(playing&&!firstOnly)||next*meta.fps-k>=1e-5;
  const ahead=lowLimits||coarse()?6:14,keep=ahead+4;
  want(k,undefined,playing);
  if(playing||needNext) want(k+1,undefined,playing);
  if(playing) for(let i=2;i<ahead;i++) want((k+i)%meta.frames,undefined,true);
  if(!(gpu.has(k)||cache.has(k))||(needNext&&!(gpu.has(k+1)||cache.has(k+1)))) {loading(true);return;}
  loading(false);
  let spawn;
  for(let i=shown+1;i<=k;i++) if(cache.has(i)) spawn=cache.get(i);
  if(!gpu.has(k)) gpu.load(cache.get(k));
  if(needNext&&!gpu.has(k+1)) gpu.load(cache.get(k+1));
  t=next;
  shown=k;
  for(const i of cache.keys()) if((i<=k||i>k+keep)&&!(i<ahead&&k>meta.frames-keep)) cache.delete(i);
  const autoActive=settings.scale==='Auto'&&!useQs&&playing&&!manual;
  const panicNext=gov.frame(rawDt,now,autoActive);
  if(panicNext>=0) applyAuto(panicNext);
  const eye=view(dt);
  const fade=playing?Math.min(1,.25+t/.4,.25+(duration()-t)/.4):1;
  gpu.render({measure:profile,k,f:t*meta.fps-k,dt:step,spawn,view:eye,fade,frozen:!playing&&!moved,shutter:step?1/120*settings.speed:0});
  if(autoActive||(!playing&&!waiting.length)) {
    const subAt=inFlight===0?performance.now():0;
    const gRef=gpu;
    inFlight++;
    gRef.dev.queue.onSubmittedWorkDone().then(()=>{
      if(gpu!==gRef) return;
      inFlight=Math.max(0,inFlight-1);
      if(subAt) gov.noteIdle(performance.now()-subAt,performance.now());
      if(!inFlight&&needLoop()) wake();
    },()=>{if(gpu===gRef) inFlight=Math.max(0,inFlight-1);});
  }
  if(!firstOnly) loader.hide();
  if(firstOnly||!since) {frames=0;since=now;}
  if(playing) {frames++;settings.time=t;if(frames%6===0) gui.time?.updateDisplay();}
  for(const r of waiting.splice(0)) r();
  if(playing&&now-since>500) {
    fps=frames*1000/(now-since);
    frames=0; since=now;
    $('fps-badge').textContent=Math.round(fps)+' FPS';
    const winNext=gov.window(now,autoActive);
    if(winNext>=0) applyAuto(winNext);
  }
  const moving=moved||isCameraMoving(camera);
  idle=(!playing&&!moving&&!warming&&goal===undefined)?idle+1:0;
  if(needLoop()) wake();
  else wakeSkip=true;
}
function panel() {
  const g=new window.dat.GUI({width:235}),focus=()=>camera.focusCanvas();
  gui.time=g.add(settings,'time',0,duration(),.01).name('Timeline (s)').onChange(drag).onFinishChange(release);
  g.add(settings,'speed',.05,2,.05).name('Speed (x)');
  g.add(settings,'scale',Object.keys(scales)).name('Render Scale').onChange(()=>{useQs=false;gov.setLevel(0);quality=1;needResize=true;idle=0;wake();focus();});
  g.add(settings,'restart').name('Restart (R)');
  gui.pause=g.add(settings,'paused').name('Pause (P)').onChange(v=>{setPaused(v);focus();});
  gui.camera=g.add(settings,'camera',{'Orbit':'orbit','Free Fly':'fly'}).name('Camera (V)').onChange(setCamera);
  gui.fly=g.add(settings,'fly',10,400,5).name('Fly Speed').onChange(v=>{camera.setFlySpeed(v);focus();});
  g.add(settings,'view').name('Reset View');
  if(matchMedia('(max-width:768px),(max-height:500px),(pointer:coarse)').matches) g.close();
}
function attachGpu(g) {
  gpu=g;
  const rawLook=gpu.look;
  gpu.look=v=>{rawLook(v);idle=0;wake();};
  gpu.dev.lost.then(()=>{if(!failed&&!closing&&gpu===g) onLost();});
  gpu.dev.addEventListener('uncapturederror',e=>{if(!failed&&!closing&&gpu===g&&typeof GPUOutOfMemoryError!=='undefined'&&e.error instanceof GPUOutOfMemoryError) fail('Not enough graphics memory for this scene.',{reload:true,trySmall:sceneId!=='dambreak10'});});
}
function onLost() {
  stopRaf();
  if(failed||lost) return;
  lost=true; inFlight=0;
  const old=gpu; gpu=null;
  if(old) {closing=true;try{old.dev.destroy();}catch{} closing=false;}
  if(!document.hidden) recover();
}
async function recover() {
  if(failed||!lost||recovering||document.hidden) return;
  const now=performance.now();
  if(restarts>=2||(restarts>0&&now-lastRestart<3000)) return fail('The graphics device was lost. Reload to try again.',{reload:true,trySmall:sceneId!=='dambreak10'});
  recovering=true; restarts++; lastRestart=now; loader.show();
  let s;
  try {
    s=asset('sky.webp').then(r=>r.blob()).then(b=>createImageBitmap(b,{colorSpaceConversion:'none'}));
    shapesMsg=new Promise((resolve,reject)=>{onShapes=resolve;failShapes=reject;}); shapesMsg.catch(()=>{});
    worker.postMessage({shapes:new URL('./assets/shapes3.gz',import.meta.url).href});
    const g=await renderer(canvas,Promise.resolve(meta),s,shapesMsg.then(sh=>sh.shapes));
    s=shapesMsg=null;
    if(failed) return g.dev.destroy();
    attachGpu(g); lost=false; lastRW=lastRH=0; resize(); seek(t,settings.paused?75:2);
    if(!document.hidden) wake();
  } catch {
    s?.then(img=>img?.close?.(),()=>{}); lost=false;
    fail('The graphics device was lost. Reload to try again.',{reload:true,trySmall:sceneId!=='dambreak10'});
  } finally {recovering=false;}
}
try {
  skyP=boot?.skyP;
  if(!navigator.gpu) throw Error('This demo needs WebGPU. Open it in a current version of Safari, Chrome, or Edge.');
  if(boot?.workerError) throw Error('Could not load decode.js');
  const adapterP=boot?.adapterP??navigator.gpu.requestAdapter({powerPreference:'high-performance'}).then(a=>a??navigator.gpu.requestAdapter()).catch(()=>null);
  let s=skyP??asset('sky.webp').then(r=>r.blob()).then(b=>createImageBitmap(b,{colorSpaceConversion:'none'}));
  skyP=null;
  let shapesReady=Promise.all([ready,shapesMsg]).then(([m,sh])=>{m.reach=sh.reachNorm.map(r=>r*2*m.half*1.12+.02);return sh.shapes;});
  const assetsDone=Promise.all([s.then(()=>{}),(boot?.shapesGzP??shapesReady).then(()=>{})]).catch(()=>{});
  Promise.all([ready,Promise.race([assetsDone,new Promise(r=>{prefTimer=setTimeout(r,1500);})])]).then(()=>{
    clearTimeout(prefTimer);
    if(!failed&&!settings.paused&&!scrub&&(!warming||warming.k===warming.to)&&t===0) {
      for(let i=1;i<4;i++) want(i,false,true);
    }
  }).catch(()=>{});
  const adapter=await adapterP;
  if(boot?.activeId) sceneId=boot.activeId;
  lowLimits=boot?.small??isSmall(adapter);
  if(boot?.hardFail) {s.then(img=>img?.close?.(),()=>{});fail('This device does not support the graphics limits needed for this scene.',{trySmall:boot.canSmall});throw 0;}
  const g=await renderer(canvas,ready,s,shapesReady,Promise.resolve(adapter));
  s=shapesReady=shapesMsg=null;
  if(boot) boot.skyP=boot.shapesGzP=boot.chunk0P=boot.metaP=boot.adapterP=null;
  if(failed) {g.dev.destroy();throw 0;}
  attachGpu(g);
  const untouched=!isCameraMoving(camera)&&!camera.isDragging&&!camera.isPanning&&!camera._touchN&&camera.mode==='orbit';
  resize();
  if(untouched) home();
  const onResize=()=>{needResize=true;gov.reset(true);wake();};
  for(const ev of ['resize','orientationchange']) addEventListener(ev,onResize);
  visualViewport?.addEventListener('resize',onResize);
  for(const ev of ['gesturestart','gesturechange']) addEventListener(ev,e=>e.preventDefault());
  document.addEventListener('keydown',()=>{if(isCameraMoving(camera)) {framed=false;wake();}},true);
  addEventListener('mousemove',()=>{if(camera.dirty||camera.isLocked||camera.isDragging||camera.isPanning) wake();});
  for(const ev of ['mousedown','wheel','touchstart']) canvas.addEventListener(ev,()=>{framed=false;wake();},{passive:true});
  canvas.addEventListener('touchmove',wake,{passive:true});
  if(query.get('hud')==='0') document.body.classList.add('bare');
  else {
    if(meta.gates.length) line=timeline($('timeline'),meta.gates,duration(),drag,release);
    Promise.resolve(window.__datReady).then(()=>{if(!failed&&window.dat) panel();});
  }
  $('particle-counter').textContent=(meta.water+meta.jelly).toLocaleString()+' particles';
  const settle=async n=>{
    for(let i=0;i<n;i++) await new Promise(r=>{waiting.push(r);wake();});
    await gpu?.dev.queue.onSubmittedWorkDone();
  };
  window.wave={
    get gpu() {return gpu;},camera,meta,settings,
    async seek(v,n=70) {setPaused(true);seek(v);await settle(n);},
    async film(from,count,step=1/60) {
      setPaused(true);
      seek(from);
      manual=step;
      setPaused(false);
      await settle(count);
    },
    next:settle,
    look({eye,target}) {
      const d=eye.map((v,i)=>v-target[i]),r=Math.hypot(...d);
      framed=false;
      camera.reset(canvas,r*units,target.map(v=>v*units),fov,Math.atan2(d[0],d[2]),-Math.asin(d[1]/r));
      idle=0; wake();
    },
    setPaused,
    get fps() {return fps;},get time() {return t;},get size() {return [canvas.width,canvas.height,quality];},
  };
  const onWake=()=>{
    frames=0; since=performance.now(); inFlight=0; gov.reset(false);
    if(document.hidden) {stopRaf();return;}
    if(lost) {recover();return;}
    if(gpu) {gpu.redraw();idle=Math.min(idle,105);needResize=true;wake();}
  };
  document.addEventListener('visibilitychange',onWake);
  document.addEventListener('resume',onWake);
  addEventListener('pageshow',e=>{if(e.persisted) onWake();});
  started=true;
  if(!document.hidden) raf=requestAnimationFrame(now=>{lastTime=since=now;tick(now);});
} catch(e) {if(e!==0) fail(e,{trySmall:sceneId!=='dambreak10'&&/memory/i.test(e?.message??'')});}
