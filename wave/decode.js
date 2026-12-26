let meta,gen=0,focus=0,prefetch=true,decoding=false,sPrev,sCur,vRaw=0,vLoSq=0,vHiSq=0,wakeGen;
let genP=new Promise(r=>{wakeGen=r;});
let misses=0;
const AHEAD=96,chunks=new Map(),queue=[],scratch=[Array(8),Array(8)];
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
  const reachNorm=Array.from({length:count},(_,s)=>{
    const at=s*vol; let cx=0,cy=0,cz=0,many=0,far=0;
    for(let pass=0;pass<2;pass++) for(let i=0;i<vol;i+=7) if(u16[at+i]>0x8000) {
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
  const vScale=25.4/m.fps/m.voxel;
  vRaw=vScale/127; vLoSq=(7*127/vScale)**2; vHiSq=(16*127/vScale)**2;
}
const retry=(get,stop,n=0)=>get().catch(e=>{
  if(stop?.aborted||n>2) throw e instanceof TypeError?Error('Could not load a file. Check your connection and reload.'):e;
  return new Promise(r=>setTimeout(r,100*4**n)).then(()=>retry(get,stop,n+1));
});
function chunk(i) {
  if(!chunks.has(i)) {
    const name=i<0?'first':String(i).padStart(3,'0'),stop=new AbortController();
    const data=retry(()=>fetch(meta.base+name+'.wave',{signal:stop.signal,cache:'no-cache'}).then(r=>{
      if(!r.ok) throw Error('Could not load wave chunk '+name);
      e.got=0;
      return new Response(r.body.pipeThrough(new TransformStream({transform(b,out) {
        e.got+=b.length;
        if(chunks.get(i)===e) postMessage({part:i,got:e.got});
        out.enqueue(b);
      }}))).arrayBuffer();
    }),stop.signal).catch(e=>{throw stop.signal.aborted?stop.signal.reason:e;});
    const e={data,stop,done:false,got:0};
    data.then(()=>{e.done=true;},()=>{if(chunks.get(i)===e) {chunks.delete(i);postMessage({part:i,got:0});}});
    chunks.set(i,e);
  }
  return chunks.get(i).data;
}
function drop(test) {
  for(const [i,e] of chunks) if(e&&test(i)) {chunks.delete(i);e.stop.abort();postMessage({part:i,got:0});}
}
function ahead(c) {
  const n=meta.chunks.length;
  focus=c;
  drop(i=>(i-c+n)%n>=AHEAD&&(c-i+n)%n>2);
  more();
}
function more() {
  if(!prefetch) return;
  let room=4-[...chunks.values()].filter(e=>e&&!e.done).length;
  for(let i=0;i<AHEAD&&room>0;i++) {
    const k=(focus+i)%meta.chunks.length;
    if(chunks.has(k)) continue;
    room--;
    chunk(k).then(()=>{misses=0;more();},e=>{
      if(e?.name==='AbortError') return;
      if(++misses>5) postMessage({gen,error:e.message}); else setTimeout(more,1000);
    });
  }
}
const cl=(v,m)=>{const r=Math.floor(v*0.125);return r<0?0:r>=m?m-1:r;};
function hitDiff(table,s0,X,XY,x0,x1,y0,y1,z0,z1) {
  for(let cz=z0;cz<=z1;cz++) for(let cy=y0,zo=cz*XY;cy<=y1;cy++) for(let cx=x0,yo=zo+cy*X;cx<=x1;cx++) if(table[yo+cx]!==s0) return true;
  return false;
}
function distances2(table,[X,Y,Z],yMin,yMax) {
  const sRow=X+2,sLay=sRow*(Z+2);
  if(!sPrev||sPrev.length!==sLay) {sPrev=new Uint8Array(sLay);sCur=new Uint8Array(sLay).fill(255);}
  const out=new Uint8Array(table.length*2).fill(255);
  if(yMin>yMax) return out;
  for(let dir=0;dir<2;dir++) {
    sPrev.fill(255);
    const y0=dir?yMax:yMin,yE=dir?-1:Y,yS=dir?-1:1;
    for(let y=y0;y!==yE;y+=yS) {
      for(let z=0;z<Z;z++) {
        let p=(z+1)*sRow+1,ti=X*(y+Y*z),a=255,clv=255;
        let b=Math.min(sCur[p-sRow],sPrev[p-sRow],sPrev[p],sPrev[p+sRow]);
        for(let x=0;x<X;x++,p++) {
          const j=p+1,c=Math.min(sCur[j-sRow],sPrev[j-sRow],sPrev[j],sPrev[j+sRow]);
          sCur[p]=clv=Math.min((table[ti++]>>31)&255,1+Math.min(a,b,c,clv)); a=b; b=c;
        }
      }
      for(let z=Z-1;z>=0;z--) {
        let p=(z+1)*sRow+X,oi=(X*(y+Y*z)+X-1)*2+dir,a=255,b=sCur[p+sRow],cr=255;
        for(let x=X-1;x>=0;x--,p--,oi-=2) {
          const c=sCur[p-1+sRow];
          out[oi]=cr=sCur[p]=Math.min(sCur[p],1+Math.min(a,b,c,cr)); a=b; b=c;
        }
      }
      const tmp=sPrev; sPrev=sCur; sCur=tmp;
    }
  }
  return out;
}
function markFlags(table,far2,words,[X,Y,Z]) {
  const XY=X*Y,bricks=XY*Z,out=new Uint8Array(bricks);
  for(let i=0;i<bricks;i++) {
    const w=words[i];
    if(!w) continue;
    const rvx=(w<<24)>>24,rvy=(w<<16)>>24,rvz=(w<<8)>>24,sq=rvx*rvx+rvy*rvy+rvz*rvz;
    if(sq<vLoSq) continue;
    const i2=i*2,a0=far2[i2],a1=far2[i2+1],d=a0<a1?a0:a1;
    if(d!==1&&d!==2) continue;
    const s0=table[i],gx=i%X,t=(i/X)|0,gy=t%Y,gz=(t/Y)|0;
    const vx=rvx*vRaw,vy=rvy*vRaw,vz=rvz*vRaw;
    const px=vx>0?vx:0,nx=vx<0?vx:0,py=vy>0?vy:0,ny=vy<0?vy:0,pz=vz>0?vz:0,nz=vz<0?vz:0;
    const up=hitDiff(table,s0,X,XY,cl(8*gx-px+1.5,X),cl(8*gx+5.5-nx,X),cl(8*gy-py+1.5,Y),cl(8*gy+5.5-ny,Y),cl(8*gz-pz+1.5,Z),cl(8*gz+5.5-nz,Z));
    const dn=hitDiff(table,s0,X,XY,cl(8*gx+nx+1.5,X),cl(8*gx+5.5+px,X),cl(8*gy+ny+1.5,Y),cl(8*gy+5.5+py,Y),cl(8*gz+nz+1.5,Z),cl(8*gz+5.5+pz,Z));
    if(up||dn) out[i]=(up?1:0)|(dn?2:0)|(sq>=vHiSq?4:0);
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
    chunks.get(-1)?.stop.abort();
    chunks.set(-1,null);
    const data=await Promise.race([chunk(0),genP]);
    if(g!==gen||!data) return;
    ahead(c);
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
  const [X,Y,Z]=dims,stride=X*Y;
  const table=new Int32Array(bricks).fill(-2);
  const signs=new Int8Array(sign.buffer,0,sign.length),wet=new Uint32Array(nb+1);
  wet[0]=nb;
  const factor=meta.factor,f1=factor-1,wideNb=meta.wide*nb;
  let yMin=Y,yMax=-1;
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
      const y=((i/X)|0)%Y;
      if(y<yMin) yMin=y; if(y>yMax) yMax=y;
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
  const far2=distances2(table,dims,yMin,yMax);
  const flags=markFlags(table,far2,words,dims);
  postMessage({gen:g,k,births,total,pad,pose,bend,table,wet,coeff,flow,far2,flags,born},[pose.buffer,bend.buffer,table.buffer,wet.buffer,coeff.buffer,flow.buffer,far2.buffer,flags.buffer,born.buffer]);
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
  else if(data.shapes) retry(()=>fetch(data.shapes).then(r=>{if(!r.ok) throw Error('Could not load shapes3.gz');return r.arrayBuffer();})).then(decodeShapes).catch(e=>postMessage({shapesError:e?.message||'Could not load shapes3.gz'}));
  else if(data.base) {
    fetch(data.base+'frames.json',{cache:'no-cache'}).then(async r=>{
      if(!r.ok) throw Error('Wave data is missing. Build it with bake/pack.py first.');
      initMeta({...await r.json(),base:data.base});
      postMessage({meta});
    }).catch(e=>postMessage({error:e?.message||String(e)}));
  } else if(data.preload!==undefined) {
    prefetch=data.prefetch;
    const c=meta.table[data.preload][0];
    chunk(c).catch(()=>{});
    ahead(c);
  } else {
    if(data.prefetch!==undefined) prefetch=data.prefetch;
    if(data.gen!==gen) {
      gen=data.gen; queue.length=0;
      const r=wakeGen; genP=new Promise(f=>{wakeGen=f;}); r();
      if(data.frames.length) ahead(meta.table[data.frames[0]][0]);
    }
    for(const k of data.frames) queue.push(k);
    drain();
  }
};
