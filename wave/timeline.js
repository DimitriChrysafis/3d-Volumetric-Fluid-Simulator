const bed=29,left=12,right=102,tall=15;
const drop='M0-16C2-11.5 6-9 6-5.6A6 5.6 0 0 1-6-5.6C-6-9-2-11.5 0-16Z';
const clock=t=>`${Math.floor(t/60)}:${String(Math.floor(t%60)).padStart(2,'0')}`;
const ease=v=>{v=Math.min(1,Math.max(0,v));return v*v*(3-2*v);};

export function timeline(box,gates,length,drag,release) {
  const dams=gates.map(g=>g.start).sort((a,b)=>a-b),stops=[0,...dams,length];
  box.innerHTML=`<svg aria-hidden="true">
    <clipPath id="fill"><rect x="-7" width="14" height="17"/></clipPath>
    <path class="bed"/><path class="water"/>
    ${dams.map((s,i)=>`<path class="gate"/><text y="41" text-anchor="middle"><tspan>Dam ${i+1} </tspan><tspan class="at">${s}s</tspan></text>`).join('')}
    <g class="spray">${'<circle/>'.repeat(6)}</g>
    <g class="drop"><path d="${drop}" class="shell"/><path d="${drop}" class="water" clip-path="url(#fill)"/></g>
    <text class="clock" y="27" text-anchor="end"></text>
  </svg><input type="range" min="0" max="${length}" step="any" aria-label="Timeline">`;
  const $=s=>box.querySelector(s),all=s=>[...box.querySelectorAll(s)];
  const water=$('.water'),marker=$('.drop'),level=$('#fill rect'),time=$('.clock'),input=$('input');
  const doors=all('.gate'),labels=all('text:not(.clock)'),spray=all('circle');
  let wide=0,held=false,lastT=-1,lastSec=-1,sprayOn=true;
  const prevEase=dams.map(()=>-1);
  const x=t=>left+t/length*(wide-left-right);
  const draw=t=>{
    lastT=t;
    if(!wide) return;
    const at=x(t),next=Math.max(1,stops.findIndex((s,i)=>i&&(t<s||s===length))),last=stops[next-1],age=t-last;
    const depth=2+2*dams.reduce((sum,s)=>sum+ease((t-s)/.8),0),kick=next>1?2.2*Math.exp(-age*.9):0;
    const top=p=>bed-depth-(kick+.35)*Math.sin((at-p)*.16-t*5)*Math.min(1,(at-p)/14);
    let d=`M${left} ${bed}`;
    for(let p=left;p<at;p+=3) d+=`L${p} ${top(p).toFixed(2)}`;
    water.setAttribute('d',d+`L${at} ${bed-depth}V${bed}Z`);
    for(let i=0;i<doors.length;i++) {
      const e=ease((t-dams[i])/.5);
      if(e!==prevEase[i]) {prevEase[i]=e;doors[i].setAttribute('d',`M${x(dams[i])} ${bed-tall}V${bed-(tall-4)*e}`);}
    }
    level.setAttribute('y',-16*age/(stops[next]-last));
    marker.setAttribute('transform',`translate(${at} ${bed-depth}) scale(${next>1?ease((age-.1)/.6):1})`);
    const on=next>1&&age<.9;
    if(on||sprayOn) {
      sprayOn=on;
      for(let i=0;i<spray.length;i++) {
        const c=spray[i],v=(i-2.5)*18;
        c.setAttribute('r',on?2.2*(1-age/.9):0);
        if(on) c.setAttribute('transform',`translate(${x(last)+v*age} ${bed-12-(44-Math.abs(v)*.4)*age+66*age*age})`);
      }
    }
    const sec=Math.floor(t);
    if(sec!==lastSec) {lastSec=sec;time.textContent=`${clock(t)} / ${clock(length)}`;}
    if(!held) input.value=t;
  };
  const layout=()=>{
    wide=box.clientWidth;
    if(!wide) return;
    $('.bed').setAttribute('d',`M${left} ${bed}.5H${x(length)}`);
    labels.forEach((l,i)=>{l.setAttribute('x',x(dams[i]));l.firstChild.style.display=wide<460?'none':'';});
    time.setAttribute('x',wide-12);
    prevEase.fill(-1);
    if(lastT>=0) draw(lastT);
  };
  const letGo=()=>{if(held) {held=false;release(Number(input.value));}};
  const scrubAt=clientX=>{const r=input.getBoundingClientRect(),v=Math.max(0,Math.min(length,(clientX-r.left-6)/Math.max(1,r.width-12)*length));input.value=v;held=true;drag(v);};
  let touchId=-1;
  const endAll=()=>{touchId=-1;letGo();};
  const end=e=>{if(touchId<0||e.pointerId===touchId) endAll();};
  input.addEventListener('touchstart',e=>{e.preventDefault();},{passive:false});
  input.addEventListener('touchcancel',endAll);
  input.onpointerdown=e=>{if(e.pointerType==='touch') {e.preventDefault();touchId=e.pointerId;input.setPointerCapture?.(e.pointerId);scrubAt(e.clientX);}};
  input.onpointermove=e=>{if(e.pointerId===touchId) scrubAt(e.clientX);};
  input.oninput=()=>{if(touchId<0) {held=true;drag(Number(input.value));}};
  input.onchange=()=>{if(touchId<0) letGo();};
  input.onblur=endAll;
  input.onpointerup=input.onpointercancel=end;
  addEventListener('pointerup',end);
  addEventListener('pointercancel',end);
  addEventListener('blur',endAll);
  addEventListener('touchcancel',endAll);
  new ResizeObserver(layout).observe(box);
  box.style.contain='layout style';
  box.hidden=false;
  layout();
  return t=>{if(t!==lastT) draw(t);};
}
