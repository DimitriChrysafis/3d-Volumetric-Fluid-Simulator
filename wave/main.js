import { Camera } from '../camera.js?v=20261222a';
import { renderer } from './gpu.js?v=20261224a';

const $=id=>document.getElementById(id);
const canvas=$('fluidCanvas'),query=new URLSearchParams(location.search),units=20;
const scene={
  waves:{data:'./data/',far:17.2,target:[8.2,1.4,2.6]},
  dambreak:{data:{10:'./dam_10m/',82:'./dam/'}[query.get('size')]??'./dam_40m/',far:31,target:[13.6,3.2,3]},
}[query.get('scene')];
const boot=window.__waveBoot;
delete window.__waveBoot;
const worker=boot?.worker??new Worker(new URL('./decode.js?v=20261224a',import.meta.url),{type:'module'});
const profile=query.get('profile')==='1';
const cache=new Map(),pending=new Set(),waiting=[];
const scales={'Auto':0,'1.0x':1,'0.75x':.75,'0.5x':.5};
const settings={
  scale:'Auto',time:0,speed:1,paused:query.get('play')==='0',
  camera:'orbit',fly:120,restart:()=>seek(0),view:home,
};
let gpu,meta,failed=false,t=0,shown=-1,lastTime=0,warming,quality=1,slow=0,quick=0,hold=16,raised=false,frames=0,fps=0,since=0,manual=0,busy=false,scrub=false,goal,gen=0;
let gui={},moved=true,hint='',hintTimer,chunk0Gate,skyP,pausedBusy=false;

function fail(e) {
  if(failed) return;
  failed=true;
  if(boot) boot.dead=true;
  skyP?.then(s=>s?.close?.(),()=>{}); skyP=null;
  worker.terminate(); note('');
  $('error-message').style.display='block';
  $('error-reason').textContent=e?.message??e;
  console.error(e);
}
async function asset(name) {
  const r=await fetch(new URL('./assets/'+name,import.meta.url));
  if(!r.ok) throw Error('Could not load '+name);
  return r;
}
let onMeta,failMeta,onShapes,failShapes;
const shapesMsg=new Promise((resolve,reject)=>{onShapes=resolve;failShapes=reject;});
const onMsg=data=>{
  if(data.meta) {const r=onMeta;onMeta=failMeta=null;r?.(data.meta);}
  else if(data.shapes) {const r=onShapes;onShapes=failShapes=null;r?.(data);}
  else if('shapesError' in data) {const r=failShapes;onShapes=failShapes=null;r?.(Error(data.shapesError));}
  else if(data.error) {if(failMeta) {const r=failMeta;onMeta=failMeta=null;r(Error(data.error));} else fail(Error(data.error));}
  else if(data.gen===gen) {pending.delete(data.k);cache.set(data.k,data);}
};
worker.onmessage=({data})=>onMsg(data);
worker.onerror=()=>{const e=Error('Could not load decode.js');if(failMeta||failShapes) {const fm=failMeta,fs=failShapes;onMeta=failMeta=onShapes=failShapes=null;fm?.(e);fs?.(e);} else fail(e);};
if(boot) {for(const d of boot.msgs) onMsg(d); boot.msgs.length=0;}
const ready=(boot?boot.metaP:new Promise((resolve,reject)=>{onMeta=resolve;failMeta=reject;})).then(m=>{
  meta=m; meta.grain=128;
  seek(Number(query.get('t'))||0);
  if(warming.k===warming.to) want(warming.k,false,!settings.paused);
  else if(!boot?.chunk0P) worker.postMessage({preload:warming.k});
  return meta;
});
if(boot) {
  boot.shapesGzP.catch(e=>{const r=failShapes;onShapes=failShapes=null;r?.(e);});
  chunk0Gate=boot.chunk0P?boot.chunk0P.catch(()=>null).finally(()=>{chunk0Gate=null;}):null;
} else {
  worker.postMessage({base:new URL(query.get('data')??new URL(scene.data,import.meta.url),location.href).href});
  worker.postMessage({shapes:new URL('./assets/shapes.gz',import.meta.url).href});
}

const camera=new Camera(canvas),fov=.66;
function home() {
  const far=Math.max(1,1.75*innerHeight/innerWidth);
  camera.reset(canvas,scene.far*far*units,scene.target.map(v=>v*units),fov,.5,-.1);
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
};
camera.onLockError=()=>{
  hint='Click canvas to immerse cursor (or drag to look) · Arrows fly · V orbit';
  hud();
  clearTimeout(hintTimer);
  hintTimer=setTimeout(()=>{hint='';hud();},3000);
};

function want(k,loaded=gpu?.has(k),prefetch=!settings.paused&&!scrub) {
  if(k<0||k>=meta.frames||cache.has(k)||pending.has(k)||loaded) return;
  pending.add(k);
  if(chunk0Gate&&meta.table[k][0]===0) {const g=gen;chunk0Gate.then(()=>{if(!failed&&g===gen&&pending.has(k)) worker.postMessage({gen:g,frames:[k],prefetch});});}
  else worker.postMessage({gen,frames:[k],prefetch});
}
function resize() {
  const fixed=Number(query.get('scale'))||scales[settings.scale],full=Math.min(devicePixelRatio,2);
  const cw=Math.round(innerWidth*full),ch=Math.round(innerHeight*full);
  if(canvas.width!==cw||canvas.height!==ch) {canvas.width=cw;canvas.height=ch;camera.setProjection(canvas,fov);}
  const cap=fixed?1:Math.min(1,Math.sqrt(3.4e6/(innerWidth*innerHeight*full*full)));
  const d=query.has('scale')?fixed:full*(fixed||quality*cap);
  gpu.resize(Math.round(innerWidth*d/8)*8,Math.round(innerHeight*d/8)*8,cw,ch);
}
const duration=()=>(meta.frames-1)/meta.fps;
const frame=t=>Math.min(meta.frames-2,Math.floor(t*meta.fps));
function seek(v,lead=75) {
  goal=undefined;
  t=Math.min(duration(),Math.max(0,v));
  settings.time=t;
  gui.time?.updateDisplay();
  const k=frame(t);
  warming={k:Math.max(0,k-lead),to:k,start:true};
  gen++;
  cache.clear();
  pending.clear();
}
function drag(v) {scrub=true;goal=v;}
function release(v) {
  scrub=false;
  seek(v);
  camera.focusCanvas();
}
function setPaused(v) {
  settings.paused=v;
  gui.pause?.updateDisplay();
  gui.time?.updateDisplay();
}
function note(text) {$('particle-counter').textContent=text;}
function warm() {
  if(warming.start) {gpu.reset();warming.start=false;}
  for(let n=0;n<8&&warming.k<warming.to;n++) {
    for(let i=0;i<16;i++) if(warming.k+i<=warming.to+1) want(warming.k+i,false,true);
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
  if(v) {frames=0;since=lastTime;}
  if(v!==busy) {busy=v;note(v?'Loading':'');}
}
function tick(now) {
  if(failed) return;
  requestAnimationFrame(tick);
  const dt=manual||Math.min(.1,(now-lastTime)/1000);
  lastTime=now;
  if(document.hidden) return;
  if(goal!==undefined&&!warming) seek(goal,2);
  if(warming&&!warm()) {loading(true);return;}
  if(manual&&!waiting.length) return;
  const playing=!settings.paused&&!scrub;
  if(!playing&&!waiting.length&&pausedBusy&&!camera.dirty) return;
  let step=0;
  if(playing) {
    step=dt*settings.speed;
    if(t+step>=duration()) {gpu.reset();t=shown=0;}
  }
  const next=t+step,k=frame(next),needNext=playing||next*meta.fps-k>=1e-5;
  want(k,undefined,playing);
  if(needNext) want(k+1,undefined,playing);
  if(playing) for(let i=2;i<14;i++) want((k+i)%meta.frames,undefined,true);
  if(!(gpu.has(k)||cache.has(k))||(needNext&&!(gpu.has(k+1)||cache.has(k+1)))) {loading(true);return;}
  loading(false);
  let spawn;
  for(let i=shown+1;i<=k;i++) if(cache.has(i)) spawn=cache.get(i);
  if(!gpu.has(k)) gpu.load(cache.get(k));
  if(needNext&&!gpu.has(k+1)) gpu.load(cache.get(k+1));
  t=next;
  shown=k;
  for(const i of cache.keys()) if((i<=k||i>k+20)&&!(i<14&&k>meta.frames-20)) cache.delete(i);
  const eye=view(dt);
  const fade=playing?Math.min(1,.25+t/.4,.25+(duration()-t)/.4):1;
  const measure=profile||playing&&now-since>250&&(slow>0||quality<1&&quick>=hold-1);
  gpu.render({measure,k,f:t*meta.fps-k,dt:step,spawn,view:eye,fade,frozen:!playing&&!moved,shutter:step?1/120*settings.speed:0});
  if(!playing&&!waiting.length) {pausedBusy=true;gpu.dev.queue.onSubmittedWorkDone().then(()=>{pausedBusy=false;},()=>{pausedBusy=false;});}
  frames++;
  if(playing) {settings.time=t;if(frames%6===0) gui.time?.updateDisplay();}
  for(const r of waiting.splice(0)) r();
  if(now-since>500) {
    fps=frames*1000/(now-since);
    frames=0; since=now;
    $('fps-badge').textContent=Math.round(fps)+' FPS';
    if(settings.scale==='Auto'&&!query.has('scale')&&playing&&!manual) {
      const load=Object.values(gpu.ms).reduce((a,b)=>a+b,0);
      slow=fps<57?slow+1:0;
      quick=fps>58?quick+1:0;
      if(quick>8) raised=false;
      if(slow>1&&quality>.45&&!(load>0&&load<12)) {
        hold=raised?Math.min(128,hold*2):16;
        quality=Math.max(.45,quality*Math.sqrt(Math.max(.5,fps/63)));
        slow=0; raised=false; resize();
      }
      if(quick>hold&&quality<1) {
        quick=0; raised=!(load>11);
        if(raised) {quality=Math.min(1,quality*1.12);resize();}
      }
    }
  }
}
function panel() {
  const g=new window.dat.GUI({width:235}),focus=()=>camera.focusCanvas();
  gui.time=g.add(settings,'time',0,duration(),.01).name('Timeline (s)').onChange(drag).onFinishChange(release);
  g.add(settings,'speed',.05,2,.05).name('Speed (x)');
  g.add(settings,'scale',Object.keys(scales)).name('Render Scale').onChange(()=>{quality=1;slow=quick=0;resize();focus();});
  g.add(settings,'restart').name('Restart (R)');
  gui.pause=g.add(settings,'paused').name('Pause (P)').onChange(focus);
  gui.camera=g.add(settings,'camera',{'Orbit':'orbit','Free Fly':'fly'}).name('Camera (V)').onChange(setCamera);
  gui.fly=g.add(settings,'fly',10,400,5).name('Fly Speed').onChange(v=>{camera.setFlySpeed(v);focus();});
  g.add(settings,'view').name('Reset View');
  if(matchMedia('(max-width:768px),(max-height:500px),(pointer:coarse)').matches) g.close();
}
try {
  skyP=boot?.skyP;
  if(!navigator.gpu) throw Error('This demo needs WebGPU. Open it in a current version of Chrome.');
  if(boot?.workerError) throw Error('Could not load decode.js');
  note('Loading');
  const s=skyP??asset('sky.webp').then(r=>r.blob()).then(b=>createImageBitmap(b,{colorSpaceConversion:'none'}));
  skyP=null;
  const shapesReady=Promise.all([ready,shapesMsg]).then(([m,s])=>{m.reach=s.reachNorm.map(r=>r*2*m.half*1.12+.02);return s.shapes;});
  gpu=await renderer(canvas,ready,s,shapesReady,boot?.adapterP);
  if(failed) {gpu.dev.destroy();throw 0;}
  gpu.dev.lost.then(e=>fail(e.message||'The graphics device was lost. Reload the page.'));
  resize();
  home();
  camera.setFlySpeed(settings.fly);
  addEventListener('resize',resize);
  if(query.get('hud')==='0') document.body.classList.add('bare');
  else {
    Promise.resolve(window.__datReady).then(()=>{if(!failed&&window.dat) panel();});
  }
  addEventListener('keydown',e=>{
    if(e.repeat||e.metaKey||e.ctrlKey||e.altKey||e.target.matches?.('input[type=text],select')) return;
    if(e.code==='KeyP') setPaused(!settings.paused);
    if(e.code==='KeyV') setCamera(camera.mode==='fly'?'orbit':'fly');
    if(e.code==='KeyR') seek(0);
  });
  note('');
  const settle=async n=>{
    for(let i=0;i<n;i++) await new Promise(r=>waiting.push(r));
    await gpu.dev.queue.onSubmittedWorkDone();
  };
  window.wave={
    gpu,camera,meta,settings,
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
      camera.reset(canvas,r*units,target.map(v=>v*units),fov,Math.atan2(d[0],d[2]),-Math.asin(d[1]/r));
    },
    setPaused,
    get fps() {return fps;},get time() {return t;},get size() {return [canvas.width,canvas.height,quality];},
  };
  document.addEventListener('visibilitychange',()=>{frames=0;since=performance.now();});
  requestAnimationFrame(now=>{lastTime=since=now;tick(now);});
} catch(e) {fail(e);}
