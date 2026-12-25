let meta,gen=0,focus=0,busy=false,prefetch=true,decoding=false,distBuf,distX=0,distY=0,distZ=0,wakeGen;
let genP=new Promise(r=>{wakeGen=r;});
const chunks=new Map(),queue=[],scratch=[Array(8),Array(8)];
const zig=v=>(v>>>1)^-(v&1),med=(l,u,c)=>Math.max(Math.min(l,u),Math.min(Math.max(l,u),l+u-c));
const D=new Int8Array(256*3);
for(let c=0;c<256;c++) for(let a=0,q=c;a<3;a++,q=q/6|0) D[c*3+a]=q%6<5?zig(q%6):127;

function f16(v) {
  if(!v) return 0;
  const s=v<0?0x8000:0,a=v<0?-v:v,b=31-Math.clz32(a),d=b-10;
  return b<=10?s|(((b+1)<<10)+(a<<(10-b))):s|(((b+1)<<10)+((a+(1<<(d-1))-1+((a>>>d)&1))>>>d));
}
async function decodeShapes(gz) {
  const ds=new DecompressionStream('gzip'),w=ds.writable.getWriter();
  w.write(gz).catch(()=>{}); w.close().catch(()=>{});
  const bytes=new Uint8Array(await new Response(ds.readable).arrayBuffer()),row=128;
  const pad=row+1,slice=pad*pad,vol=row**3,count=bytes.length/vol|0,n=count*vol;
  const bad=()=>Error('The shape file is damaged');
  if(!count||((bytes.length-n)&1)) throw bad();
  const deltas=new Int8Array(bytes.buffer,0,n),esc=new Int16Array(bytes.buffer,n);
  const u16=new Uint16Array(n),lut=new Uint16Array(1639);
  for(let v=-819;v<=819;v++) lut[v+819]=f16(v);
  let prev=new Int16Array(slice),cur=new Int16Array(slice),ep=0;
  for(let at=0;at<n;prev.fill(0)) for(let z=0;z<row;z++) {
    const p0=prev,c0=cur;
    for(let y=1;y<=row;y++) for(let q=y*pad+1,v=0,prevCol=0,x=0;x<row;x++,q++,at++) {
      const col=c0[q-pad]+p0[q]-p0[q-pad],p=Math.max(-819,Math.min(819,v+col-prevCol));
      prevCol=col;
      const d=deltas[at];
      v=d===-128?(ep<esc.length?p+esc[ep++]:999):p+d;
      if(v<-819||v>819) throw bad();
      c0[q]=v; u16[at]=lut[v+819];
    }
    prev=c0; cur=p0;
  }
  if(ep!==esc.length) throw bad();
  const reachNorm=Array.from({length:n/row**3},(_,s)=>{
    const at=s*row**3; let cx=0,cy=0,cz=0,many=0,far=0;
    for(let pass=0;pass<2;pass++) for(let i=0;i<row**3;i+=7) if(u16[at+i]>0x8000) {
      const x=i&127,y=(i>>7)&127,z=i>>14;
      if(pass) far=Math.max(far,(x-cx/many)**2+(y-cy/many)**2+(z-cz/many)**2); else {cx+=x;cy+=y;cz+=z;many++;}
    }
    return Math.sqrt(far)/row;
  });
  if(reachNorm.length===3) reachNorm.push(0.5/1.24);
  postMessage({shapes:u16,reachNorm},[u16.buffer]);
}

async function inflate(data,s,i,g) {
  const stream=new DecompressionStream('deflate'),writer=stream.writable.getWriter();
  writer.write(data).catch(()=>{});
  writer.close().catch(()=>{});
  const reader=stream.readable.getReader(),stop=()=>{reader.cancel().catch(()=>{});writer.abort().catch(()=>{});};
  let b=i?scratch[s][i]||(scratch[s][i]=new Uint8Array(65536)):null,parts=i?null:[],at=0;
  try {
    for(;;) {
      const {done,value}=await reader.read();
      if(g!==gen) {stop();return;}
      if(done) break;
      if(i) {
        if(at+value.length>b.length) {
          const nb=new Uint8Array(Math.max(b.length*2,(at+value.length+3)&~3));
          nb.set(b.subarray(0,at)); b=scratch[s][i]=nb;
        }
        b.set(value,at);
      } else parts.push(value);
      at+=value.length;
    }
  } catch(e) {stop();throw e;}
  if(i) return b.subarray(0,at);
  if(parts.length===1&&parts[0].byteLength===parts[0].buffer.byteLength) return parts[0].buffer;
  const out=new Uint8Array(at);
  for(let i=0,p=0;i<parts.length;i++) {out.set(parts[i],p);p+=parts[i].length;}
  return out.buffer;
}
function initMeta(m) {
  const g=m.group||30,v=new Int32Array(8);
  let off=0;
  if(m.packed) m.table=Array.from({length:m.frames},(_,k)=>{
    if(k%g===0) off=0;
    const p=m.packed.map((c,i)=>(v[i]+=c[k])),row=[k/g|0,off,p];
    off+=p.reduce((a,b)=>a+b,0);
    return row;
  });
  meta=m;
}
function chunk(i) {
  if(!chunks.has(i)) {
    const name=i<0?'first':String(i).padStart(3,'0'),stop=new AbortController();
    const data=fetch(meta.base+name+'.wave',{signal:stop.signal,cache:'no-cache'}).then(r=>{
      if(!r.ok) throw Error('Could not load wave chunk '+name);
      return r.arrayBuffer();
    });
    const e={data,stop,done:false};
    data.then(()=>{e.done=true;},()=>{if(chunks.get(i)===e) chunks.delete(i);});
    chunks.set(i,e);
  }
  return chunks.get(i).data;
}
function drop(test) {
  for(const [i,e] of chunks) if(e&&test(i,e)) {chunks.delete(i);e.stop.abort();}
}
async function ahead(c) {
  const n=meta.chunks.length;
  focus=c;
  drop(i=>(i-c+n)%n>7&&(c-i+n)%n>2);
  if(busy||!prefetch) return;
  busy=true;
  const next=()=>[0,1,2,3,4,5,6].map(i=>(focus+i)%n).find(i=>!chunks.get(i)?.done);
  for(let i=next();prefetch&&i!==undefined;i=next()) try {await chunk(i);} catch(e) {if(e?.name!=='AbortError') break;}
  busy=false;
}
function distances(table,[X,Y,Z]) {
  const row=X+2,layer=row*(Y+2);
  if(X!==distX||Y!==distY||Z!==distZ) {distBuf=new Uint8Array(layer*(Z+2)).fill(255);distX=X;distY=Y;distZ=Z;}
  const d=distBuf,out=new Uint8Array(table.length);
  for(let z=0,i=layer+row+1,ti=0;z<Z;z++,i+=2*row) for(let y=0;y<Y;y++,i+=2) {
    let k=i-layer,a=255,b=Math.min(d[i-row],d[k-row],d[k],d[k+row]),p=255;
    for(let x=0;x<X;x++,i++) {
      const j=i+1,kl=j-layer,c=Math.min(d[j-row],d[kl-row],d[kl],d[kl+row]);
      p=d[i]=Math.min((table[ti++]>>31)&255,1+Math.min(a,b,c,p)); a=b; b=c;
    }
  }
  for(let z=0,i=d.length-layer-row-2,ti=table.length-1;z<Z;z++,i-=2*row) for(let y=0;y<Y;y++,i-=2) {
    let k=i+layer,a=255,b=Math.min(d[i+row],d[k-row],d[k],d[k+row]),p=255;
    for(let x=0;x<X;x++,i--) {
      const j=i-1,kl=j+layer,c=Math.min(d[j+row],d[kl-row],d[kl],d[kl+row]);
      out[ti--]=p=d[i]=Math.min(d[i],1+Math.min(a,b,c,p)); a=b; b=c;
    }
  }
  return out;
}
function part3(v) {
  v&=0x09249249; v=(v|v>>>2)&0x030c30c3; v=(v|v>>>4)&0x0300f00f; v=(v|v>>>8)&0x030000ff;
  return (v|v>>>16)&1023;
}
async function prepare(k,g,s) {
  const [c,offset,packed]=meta.table[k],need=packed.reduce((a,b)=>a+b,0);
  const unpack=buf=>{
    let at=offset;
    const tasks=packed.map((n,i)=>{const part=new Uint8Array(buf,at,n);at+=n;return inflate(part,s,i,g);});
    return Promise.all(tasks).catch(async e=>{await Promise.allSettled(tasks);throw e;});
  };
  const useFirst=k===0&&meta.first&&!chunks.get(0)?.done&&chunks.get(-1)!==null;
  let parts;
  try {
    let timer;
    const late=useFirst?new Promise((_,no)=>{timer=setTimeout(no,500,Error('first.wave is late'));}):genP;
    const data=await Promise.race([chunk(useFirst?-1:c),late,genP]).finally(()=>clearTimeout(timer));
    if(g!==gen||!data) return;
    ahead(c);
    if(data.byteLength<offset+need) throw Error('A wave frame is incomplete');
    parts=await unpack(data);
  } catch(e) {
    if(!useFirst||g!==gen) throw e;
    chunks.set(-1,null);
    const data=await Promise.race([chunk(0),genP]);
    if(g!==gen||!data) return;
    if(data.byteLength<offset+need) throw Error('A wave frame is incomplete');
    parts=await unpack(data);
  }
  if(g!==gen) return;
  return {k,g,parts};
}
function decodeFrame({k,g,parts}) {
  const [head,s,gaps,q,lowBuf,values,motion,sign]=parts;
  const low=lowBuf.length,nb=low/meta.wide/2,coeff=new Uint8Array((nb*(meta.wide+meta.total)+3)&~3);
  coeff.set(lowBuf);
  const [,births,total]=new Uint32Array(head,0,3);
  const pad=new Float32Array(head,12,1)[0],pose=new Float32Array(head,16);
  const dims=meta.field.map(v=>v/8),bricks=dims[0]*dims[1]*dims[2];
  const n=meta.bend**3,half=s.length/2;
  const bend=new Float32Array(n*4*meta.bodies.length);
  meta.bodies.forEach((_,b)=>{
    for(let a=0;a<3;a++) for(let i=0;i<n;i++) {
      const j=(b*3+a)*n+i;
      bend[(b*n+i)*4+a]=zig(s[j]|s[half+j]<<8)*40/20000;
    }
  });
  const table=new Int32Array(bricks).fill(-2);
  const signs=new Int8Array(sign.buffer,0,sign.length),wet=new Uint32Array(nb+1);
  wet[0]=nb;
  const factor=meta.factor,f1=factor-1,wideNb=meta.wide*nb;
  for(let i=0,j=0;i<bricks;i++) {
    const v=signs[i];
    if(v===1) continue;
    if(v<0) table[i]=-1;
    else if(v===0||v===2) {
      if(v===2) for(let c=0;c<10;c++) {
        const l=c*nb+j,h=l+wideNb,u=coeff[l]|coeff[h]<<8,a=factor*u+(u&1)*f1;
        coeff[l]=a; coeff[h]=a>>8;
      }
      table[i]=j; wet[++j]=i;
    }
  }
  const width=meta.total-meta.wide;
  let cursor=0,j=0;
  for(let i=0;i<gaps.length;i++) {
    cursor+=gaps[i];
    if(gaps[i]===255) continue;
    if(cursor>=width*nb||j>=values.length) throw Error('Invalid wave coefficients');
    const row=(cursor/width)|0;
    coeff[low+(cursor-row*width)*nb+row]=values[j++];
    cursor++;
  }
  if(j!==values.length) throw Error('Missing wave coefficients');
  const [X,Y,Z]=dims,stride=X*Y;
  if(motion.length<bricks) throw Error('Invalid wave flow');
  const vel=new Int8Array(motion.buffer,0,motion.length),flow=new Int8Array(bricks*4),words=new Int32Array(flow.buffer);
  let t=bricks;
  for(let y=0,idx=0;y<Y;y++) for(let z=0;z<Z;z++) {
    let at=X*(y+Y*z),left=0,corner=0;
    for(let x=0;x<X;x++,at++) {
      const code=motion[idx++],up=z?words[at-stride]:0;
      if(!code) {
        if(up===corner) {if(left) words[at]=left; corner=up; continue;}
        if(left===corner) {words[at]=left=up; corner=up; continue;}
        if(!left&&!up) {corner=0; continue;}
      }
      let v=0,o=code*3;
      for(let a=0;a<24;a+=8) {
        let d=code?D[o++]:0; if(d===127) d=vel[t++];
        const sh=24-a;
        v|=((d+med(left<<sh>>24,up<<sh>>24,corner<<sh>>24))&255)<<a;
      }
      words[at]=left=v; corner=up;
    }
  }
  if(t!==vel.length) throw Error('Invalid wave flow');
  const speed=new Int8Array(q.buffer,births*4,births*3),born=new Float32Array(births*8);
  const velocity=new Int8Array(3);
  const cell=Math.max(...meta.cells)*meta.dx/1024;
  for(let i=0,code=0;i<births;i++) {
    code+=(q[i]|q[births+i]<<8|q[births*2+i]<<16)+q[births*3+i]*16777216;
    for(let a=0;a<3;a++) {
      born[i*8+a]=(part3(code>>>a)+.5)*cell-meta.lo;
      velocity[a]+=speed[a*births+i];
      born[i*8+4+a]=velocity[a]/4;
    }
    born[i*8+7]=q[births*7+i];
  }
  const far=distances(table,dims);
  postMessage({gen:g,k,births,total,pad,pose,bend,table,wet,coeff,flow,far,born},[pose.buffer,bend.buffer,table.buffer,wet.buffer,coeff.buffer,flow.buffer,far.buffer,born.buffer]);
}
async function drain() {
  if(decoding) return;
  decoding=true;
  let slot=0,next=null,nextG=0;
  try {
    while(queue.length||next) {
      const g=next?nextG:gen,cur=next??prepare(queue.shift(),g,slot);
      next=null;
      let res;
      try {res=await cur;} catch(e) {if(g===gen&&e?.name!=='AbortError') postMessage({gen:g,error:e?.message||String(e)}); continue;}
      if(!res||g!==gen) continue;
      slot^=1;
      if(queue.length) {nextG=g;next=prepare(queue.shift(),g,slot);}
      try {decodeFrame(res);} catch(e) {if(g===gen) postMessage({gen:g,error:e?.message||String(e)});}
    }
  } finally {decoding=false;}
}
onmessage=({data})=>{
  if(data.meta) initMeta(data.meta);
  else if(data.chunk!==undefined) {if(!chunks.has(data.chunk)) chunks.set(data.chunk,data.data?{data:Promise.resolve(data.data),stop:new AbortController(),done:true}:null);}
  else if(data.shapesGz) decodeShapes(data.shapesGz).catch(e=>postMessage({shapesError:e?.message||'The shape file is damaged'}));
  else if(data.shapes) fetch(data.shapes).then(r=>{if(!r.ok) throw Error('Could not load shapes3.gz');return r.arrayBuffer();}).then(decodeShapes).catch(e=>postMessage({shapesError:e?.message||'Could not load shapes3.gz'}));
  else if(data.base) {
    const list=name=>fetch(data.base+name,{cache:'no-cache'});
    list('frames.json').then(r=>r.ok?r:list('wave.json')).then(async r=>{
      if(!r.ok) throw Error('Wave data is missing. Build it with bake/pack.py first.');
      initMeta({...await r.json(),base:data.base});
      postMessage({meta});
    }).catch(e=>postMessage({error:e?.message||String(e)}));
  } else if(data.preload!==undefined) {
    chunk(data.preload===0&&meta.first&&chunks.get(-1)!==null?-1:meta.table[data.preload][0]).catch(()=>{});
  } else {
    if(data.prefetch!==undefined) prefetch=data.prefetch;
    if(data.gen!==gen) {
      const n=meta.chunks.length;
      gen=data.gen; queue.length=0;
      const r=wakeGen; genP=new Promise(f=>{wakeGen=f;}); r();
      if(data.frames.length) {focus=meta.table[data.frames[0]][0]; drop(i=>i>=0&&(i-focus+n)%n>7&&(focus-i+n)%n>2);}
    }
    for(const k of data.frames) queue.push(k);
    drain();
  }
};
