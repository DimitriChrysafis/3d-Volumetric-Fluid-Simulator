import { Camera } from '../camera.js?v=20261222a';
import { renderer } from './gpu.js';

const $=id=>document.getElementById(id);
const canvas=$('fluidCanvas'),query=new URLSearchParams(location.search),units=20;
const scene={
  waves:{data:'./data/',far:17.2,target:[8.2,1.4,2.6]},
  dambreak:{data:{10:'./dam_10m/',82:'./dam/'}[query.get('size')]??'./dam_40m/',far:31,target:[13.6,3.2,3]},
}[query.get('scene')];
const worker=new Worker(new URL('./decode.js',import.meta.url),{type:'module'});
const profile=query.get('profile')==='1';
const cache=new Map(),pending=new Set(),waiting=[];
const scales={'Auto':0,'1.0x':1,'0.75x':.75,'0.5x':.5};
const settings={
  scale:'Auto',time:0,speed:1,paused:query.get('play')==='0',
  camera:'orbit',fly:120,restart:()=>seek(0),view:home,
};
let gpu,meta,failed=false,t=0,shown=-1,lastTime=0,warming,quality=1,slow=0,quick=0,hold=16,raised=false,frames=0,fps=0,since=0,manual=0,busy=false,scrub=false,goal,gen=0;
let gui={},moved=true,hint='',hintTimer;

function fail(e) {
  failed=true;
  $('error-message').style.display='block';
  $('error-reason').textContent=e.message??e;
  console.error(e);
}
async function asset(name) {
  const r=await fetch(new URL('./assets/'+name,import.meta.url),{cache:'no-cache'});
  if(!r.ok) throw Error('Could not load '+name);
  return r;
}
const ready=new Promise((resolve,reject)=>{
  worker.onmessage=({data})=>data.error?reject(Error(data.error)):resolve(data.meta);
  worker.onerror=()=>reject(Error('Could not load decode.js'));
}).then(m=>{
  meta=m;
  seek(Number(query.get('t'))||0);
  worker.postMessage({preload:warming.k});
});
worker.postMessage({base:new URL(query.get('data')??new URL(scene.data,import.meta.url),location.href).href});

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

function want(k,loaded=gpu.has(k)) {
  if(k<0||k>=meta.frames||cache.has(k)||pending.has(k)||loaded) return;
  pending.add(k);
  worker.postMessage({gen,frames:[k]});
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
function setPaused(v) {
  settings.paused=v;
  gui.pause?.updateDisplay();
  gui.time?.updateDisplay();
}
function note(text) {$('particle-counter').textContent=text;}
function warm() {
  if(warming.start) {gpu.reset();warming.start=false;}
  for(let n=0;n<8&&warming.k<warming.to;n++) {
    for(let i=0;i<16;i++) if(warming.k+i<=warming.to+1) want(warming.k+i,false);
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
  let step=0;
  if(playing) {
    step=dt*settings.speed;
    if(t+step>=duration()) {gpu.reset();t=shown=0;}
  }
  const next=t+step,k=frame(next);
  for(let i=0;i<14;i++) want((k+i)%meta.frames);
  if(![k,k+1].every(i=>gpu.has(i)||cache.has(i))) {loading(true);return;}
  loading(false);
  let spawn;
  for(let i=shown+1;i<=k;i++) if(cache.has(i)) spawn=cache.get(i);
  for(const i of [k,k+1]) if(!gpu.has(i)) gpu.load(cache.get(i));
  t=next;
  shown=k;
  for(const i of cache.keys()) if((i<k-1||i>k+20)&&!(i<14&&k>meta.frames-20)) cache.delete(i);
  const eye=view(dt);
  const fade=playing?Math.min(1,.25+t/.4,.25+(duration()-t)/.4):1;
  const measure=profile||playing&&now-since>250&&(slow>0||quality<1&&quick>=hold-1);
  gpu.render({measure,k,f:t*meta.fps-k,dt:step,spawn,view:eye,fade,frozen:!playing&&!moved,shutter:step?1/120*settings.speed:0});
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
  gui.time=g.add(settings,'time',0,duration(),.01).name('Timeline (s)').onChange(v=>{scrub=true;goal=v;}).onFinishChange(v=>{scrub=false;seek(v);focus();});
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
  if(!navigator.gpu) throw Error('This demo needs WebGPU. Open it in a current version of Chrome.');
  note('Loading');
  const [,sky,packed]=await Promise.all([ready,
    asset('sky.webp').then(r=>r.blob()).then(b=>createImageBitmap(b,{colorSpaceConversion:'none'})),
    asset('shapes.gz').then(r=>new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())]);
  const bytes=new Uint8Array(packed),n=bytes.length/2,shapes=new Float16Array(n),row=128;
  for(let i=0;i<n;i+=row) for(let j=i,v=0;j<i+row;j++) {
    v=(v+(bytes[j]|bytes[n+j]<<8))<<16>>16;
    shapes[j]=v/8192;
  }
  meta.grain=row;
  meta.reach=Array.from({length:n/row**3},(_,s)=>{
    const at=s*row**3;
    let cx=0,cy=0,cz=0,many=0,far=0;
    for(let pass=0;pass<2;pass++) for(let i=0;i<row**3;i+=7) if(shapes[at+i]<0) {
      const x=i%row,y=Math.floor(i/row)%row,z=Math.floor(i/row/row);
      if(pass) far=Math.max(far,(x-cx/many)**2+(y-cy/many)**2+(z-cz/many)**2);
      else {cx+=x;cy+=y;cz+=z;many++;}
    }
    return Math.sqrt(far)/row*2*meta.half*1.12+.02;
  });
  gpu=await renderer(canvas,meta,sky,new Uint16Array(shapes.buffer));
  gpu.dev.lost.then(e=>fail(e.message||'The graphics device was lost. Reload the page.'));
  worker.onmessage=({data})=>{
    if(data.error) return fail(data.error);
    if(data.gen!==gen) return;
    pending.delete(data.k);
    cache.set(data.k,data);
  };
  resize();
  home();
  camera.setFlySpeed(settings.fly);
  addEventListener('resize',resize);
  if(query.get('hud')==='0') document.body.classList.add('bare');
  else panel();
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
