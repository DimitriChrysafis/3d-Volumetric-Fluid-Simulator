let meta,dims,gen=0,focus=0,through=-1,prefetch=true,decoding=false,sPrev,sCur,vRaw=0,vLoSq=0,vHiSq=0,wakeGen;
let misses=0,lookahead=0,retryTimer=0,reading;
const EMPTY=new Uint8Array(0),AHEAD=96,chunks=new Map(),downloaded=new Set(),queue=[],scratch=[Array(8),Array(8)];
const zig=v=>(v>>>1)^-(v&1),med=(l,u,c)=>Math.max(Math.min(l,u),Math.min(Math.max(l,u),l+u-c));
const D=new Int8Array(256*3),coord=new Float32Array(1024);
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
  const slice=row*row,vol=row**3,count=bytes.length/vol|0,n=count*vol;
  const bad=()=>Error('The shape file is damaged');
  if(!count||((bytes.length-n)&1)) throw bad();
  const deltas=new Int8Array(bytes.buffer,0,n),esc=new Int16Array(bytes.buffer,n);
  const u16=new Uint16Array(n),lut=new Uint16Array(1639);
  for(let v=-819;v<=819;v++) lut[v+819]=f16(v);
  const prev=new Int16Array(slice),above=new Int16Array(row),words=new Uint32Array(bytes.buffer,0,n/4);
  let ep=0;
  for(let at=0;at<n;prev.fill(0)) for(let z=0;z<row;z++) {
    above.fill(0);
    let q=0;
    if(z) {
      const start=at/4,end=start+slice/4;
      let i=start;
      while(i<end&&!(words[i]|words[i+1]|words[i+2]|words[i+3])) i+=4;
      q=((i-start)*4)&-row;
      if(q) u16.copyWithin(at,at-slice,at-slice+q);
      at+=q;
    }
    for(;q<slice;) for(let x=0,r=0;x<row;x++,q++,at++) {
      const last=prev[q],col=last+above[x],p=Math.max(-819,Math.min(819,r+col));
      const d=deltas[at],v=d===-128?(ep<esc.length?p+esc[ep++]:999):p+d;
      if(v<-819||v>819) throw bad();
      above[x]=v-last; r=v-col;
      prev[q]=v; u16[at]=lut[v+819];
    }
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
  const parts=[];
  let size=0;
  try {
    for(;;) {
      const {done,value}=await reader.read();
      if(g!==gen) {stop();return;}
      if(done) break;
      parts.push(value);
      size+=value.length;
    }
  } catch(e) {stop();throw e;}
  if(i===4) return parts;
  if(i&&!size) return EMPTY;
  if(parts.length===1) {
    const part=parts[0];
    if(i) return part;
    if(part.byteLength===part.buffer.byteLength) return part.buffer;
  }
  let out=scratch[s][i];
  if(!i) out=new Uint8Array(size);
  else if(!out||out.length<size) out=scratch[s][i]=new Uint8Array(Math.ceil(size*1.125/4096)*4096);
  let at=0;
  for(const part of parts) {out.set(part,at);at+=part.length;}
  return i?out.subarray(0,size):out.buffer;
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
  dims=m.field.map(v=>v/8);
  const cell=Math.max(...m.cells)*m.dx/1024;
  for(let i=0;i<coord.length;i++) coord[i]=(i+.5)*cell-m.lo;
  const vScale=25.4/m.fps/m.voxel;
  vRaw=vScale/127; vLoSq=(7*127/vScale)**2; vHiSq=(16*127/vScale)**2;
}
const retry=(get,stop,n=0)=>get(n).catch(e=>{
  if(stop?.aborted||n>2) throw e instanceof TypeError?Error('Could not load a file. Check your connection and reload.'):e;
  return new Promise((resolve,reject)=>{
    const abort=()=>{clearTimeout(timer);reject(stop.reason);};
    const timer=setTimeout(()=>{stop?.removeEventListener('abort',abort);resolve();},100*4**n);
    stop?.addEventListener('abort',abort,{once:true});
  }).then(()=>retry(get,stop,n+1));
});
function chunk(i) {
  if(!chunks.has(i)) {
    const name=i<0?'first':String(i).padStart(3,'0'),stop=new AbortController();
    const repeat=downloaded.delete(i);
    const data=retry(async attempt=>{
      const r=await fetch(meta.base+name+'.wave',{signal:stop.signal,cache:attempt?'reload':repeat?'default':'no-cache'});
      if(!r.ok) throw Error('Could not load wave chunk '+name);
      if(e.got&&chunks.get(i)===e) postMessage({part:i,got:0});
      e.got=0;
      const bytes=await new Response(r.body.pipeThrough(new TransformStream({transform(b,out) {
        e.got+=b.length;
        if(chunks.get(i)===e) postMessage({part:i,got:e.got});
        out.enqueue(b);
      }}))).arrayBuffer();
      if(i>=0&&bytes.byteLength<meta.chunks[i]) throw Error('A wave chunk is incomplete');
      if(meta.cacheChunks&&i>=0&&r.status===200&&bytes.byteLength===meta.chunks[i]&&chunks.get(i)===e) downloaded.add(i);
      return bytes;
    },stop.signal).catch(e=>{throw stop.signal.aborted?stop.signal.reason:e;});
    const e={data,stop,done:false,got:0};
    data.then(()=>{
      if(chunks.get(i)!==e) return;
      e.done=true;
      if(i===0&&chunks.get(-1)?.done) chunks.set(-1,null);
      if(!gen&&lookahead&&i===0&&e.got===meta.chunks[0]) postMessage({part:i,got:e.got,firstReady:true});
    },()=>{if(chunks.get(i)===e) {chunks.delete(i);postMessage({part:i,got:0});}});
    chunks.set(i,e);
  }
  return chunks.get(i).data;
}
function drop(test) {
  for(const [i,e] of chunks) if(e&&test(i,e)) {
    if(i<0) chunks.set(i,null); else chunks.delete(i);
    e.stop.abort();
    postMessage({part:i,got:0});
  }
}
function ahead(c,trim=false) {
  const n=meta.chunks.length;
  focus=c;
  drop(i=>i<0?c>1:(i-c+n)%n>=AHEAD&&(c-i+n)%n>(i>c?4:2));
  more(trim);
}
const fetchLimit=i=>i<=through?4:(meta.prefetchSlots??4);
function more(trim=false) {
  const n=meta.chunks.length,count=Math.min(n,Math.max(prefetch?lookahead:0,through-focus+1));
  if(trim) {
    clearTimeout(retryTimer); retryTimer=0;
    const keep=new Set(queue.map(q=>meta.table[q.k][0]));
    if(reading!==undefined) keep.add(reading);
    let left=fetchLimit(focus);
    if(through>=focus) {
      const head=[...keep].find(k=>!chunks.get(k)?.done)??focus;
      if(!chunks.has(head)) left--;
      for(const [i,e] of chunks) if(e&&!e.done&&(i<0||keep.has(i))) left--;
      for(let i=focus;i<=through&&left>0;i++) {
        const e=chunks.get(i);
        if(e&&!e.done&&!keep.has(i)) {keep.add(i);left--;}
      }
    } else for(let i=0;i<count&&left;i++) {
      const k=(focus+i)%n;
      if(!chunks.get(k)?.done) {keep.add(k);left--;}
    }
    drop((i,e)=>i>=0&&!e.done&&!keep.has(i));
  }
  if(count<=0) return;
  const g=gen;
  let active=0;
  for(const e of chunks.values()) if(e&&!e.done) active++;
  for(let i=0;i<count&&active<fetchLimit(focus+i);i++) {
    const k=(focus+i)%n;
    if(chunks.has(k)) continue;
    active++;
    chunk(k).then(()=>{if(g===gen) misses=0;more();},e=>{
      if(e?.name==='AbortError') return;
      if(g===gen&&++misses>5) postMessage({gen,error:e.message});
      else if(!retryTimer) retryTimer=setTimeout(()=>{retryTimer=0;more();},1000);
    });
  }
}
const cl=(v,m)=>{const r=Math.floor(v*0.125);return r<0?0:r>=m?m-1:r;};
function hitDiff(table,s0,X,XY,x0,x1,y0,y1,z0,z1) {
  for(let cz=z0;cz<=z1;cz++) for(let cy=y0,zo=cz*XY;cy<=y1;cy++) for(let cx=x0,yo=zo+cy*X;cx<=x1;cx++) if(table[yo+cx]!==s0) return true;
  return false;
}
let layer,layerRow;
function distances2(table,[X,Y,Z],yMin,yMax) {
  const row=X+2,size=row*(Z+2);
  if(layerRow!==row||layer.length!==size) {
    layerRow=row;
    layer=new Uint8Array(size).fill(255);
    sPrev=new Uint16Array(size);
    sCur=new Uint16Array(size).fill(255);
  }
  const out=new Uint8Array(table.length*2).fill(255);
  if(yMin>yMax) return out;
  sPrev.fill(255);
  for(let y=yMin;y<=yMax;y++) {
    for(let z=0;z<Z;z++) {
      let p=(z+1)*row+1,i=X*(y+Y*z),a=255,b=layer[p-row],left=255;
      const end=p+X-1;
      for(;p<end;p+=2,i+=2) {
        const c=layer[p+1-row],d=layer[p+2-row],m=Math.min(b,c);
        layer[p]=left=Math.min((table[i]>>31)&255,1+Math.min(a,m,left));
        layer[p+1]=left=Math.min((table[i+1]>>31)&255,1+Math.min(m,d,left));
        a=c; b=d;
      }
      if(p===end) layer[p]=Math.min((table[i]>>31)&255,1+Math.min(a,b,layer[p+1-row],left));
    }
    for(let z=Z-1;z>=0;z--) {
      let p=(z+1)*row+X,i=(X*(y+Y*z)+X-1)*2,a=255,b=layer[p+row],right=255,r0=255,r1=255;
      for(let x=X-1;x>=0;x--,p--,i-=2) {
        const c=layer[p-1+row];
        out[i+1]=layer[p]=right=Math.min(layer[p],1+Math.min(a,b,c,right)); a=b; b=c;
        const v=Math.min(right,sPrev[p-row],sPrev[p],sPrev[p+row]);
        out[i]=v;
        sCur[p+1]=1+Math.min(r0,r1,v); r0=r1; r1=v;
      }
      sCur[p+1]=1+Math.min(r0,r1);
    }
    const tmp=sPrev; sPrev=sCur; sCur=tmp;
  }
  for(let dir=0;dir<2;dir++) {
    if(dir) sPrev.fill(255);
    const start=dir?yMax:yMax+1,end=dir?-1:Y,step=dir?-1:1;
    for(let y=start;y!==end;y+=step) {
      for(let z=0;z<Z;z++) {
        let p=(z+1)*row+1,i=X*(y+Y*z)*2+dir,a=255,b=255;
        const last=i+2*(X-1);
        for(;i<last;p+=2,i+=4) {
          const v=Math.min(out[i],sPrev[p-row],sPrev[p],sPrev[p+row]);
          const w=Math.min(out[i+2],sPrev[p+1-row],sPrev[p+1],sPrev[p+1+row]);
          out[i]=v; out[i+2]=w;
          const m=1+Math.min(b,v);
          sCur[p-1]=Math.min(m,1+a); sCur[p]=Math.min(m,1+w);
          a=v; b=w;
        }
        if(i===last) {
          const v=Math.min(out[i],sPrev[p-row],sPrev[p],sPrev[p+row]);
          out[i]=v;
          sCur[p-1]=1+Math.min(a,b,v); a=b; b=v; p++;
        }
        sCur[p-1]=1+Math.min(a,b);
      }
      const tmp=sPrev; sPrev=sCur; sCur=tmp;
    }
  }
  return out;
}
function markFlags(table,far2,words,[X,Y,Z]) {
  const XY=X*Y,bricks=XY*Z,out=[];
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
    if(up||dn) out.push((i<<3)|(up?1:0)|(dn?2:0)|(sq>=vHiSq?4:0));
  }
  return new Uint32Array(out);
}
function part3(v) {
  v&=0x09249249; v=(v|v>>>2)&0x030c30c3; v=(v|v>>>4)&0x0300f00f; v=(v|v>>>8)&0x030000ff;
  return (v|v>>>16)&1023;
}
async function prepare(k,g,s,warm=false) {
  const [c,offset,packed]=meta.table[k],need=packed.reduce((a,b)=>a+b,0);
  async function unpack(i) {
    let timer,data;
    try {
      reading=i;
      const pending=chunk(i);
      data=chunks.get(i).done?await pending:await new Promise((resolve,reject)=>{
        wakeGen=resolve;
        if(i<0) timer=setTimeout(reject,500,Error('first.wave is late'));
        pending.then(resolve,reject);
      });
    } finally {reading=undefined;wakeGen=null;clearTimeout(timer);}
    if(g!==gen||!data) return;
    ahead(c);
    if(data.byteLength<offset+need) throw Error('A wave frame is incomplete');
    let at=offset;
    const tasks=packed.map((n,i)=>{const part=new Uint8Array(data,at,n);at+=n;return warm&&i===1?null:inflate(part,s,i,g);});
    const parts=await Promise.all(tasks).catch(async e=>{await Promise.allSettled(tasks);throw e;});
    if(g===gen) return {k,g,parts,warm};
  }
  if(k===0&&meta.first&&!chunks.get(0)?.done&&chunks.get(-1)!==null&&(chunks.get(-1)?.done||(!warm&&!queue.length&&!chunks.has(0)))) {
    try {return await unpack(-1);} catch(e) {
      if(g!==gen) return;
      chunks.get(-1)?.stop.abort();
      chunks.set(-1,null);
    }
  }
  return unpack(c);
}
function decodeFrame({k,g,parts,warm}) {
  const [head,s,gaps,q,lowParts,values,motion,sign]=parts;
  let low=0;
  for(let i=0;i<lowParts.length;i++) low+=lowParts[i].length;
  const nb=low/meta.wide/2;
  const coeff=new Uint8Array((nb*(meta.wide+meta.total)+3)&~3);
  let offset=0;
  for(let i=0;i<lowParts.length;i++) {
    const part=lowParts[i];
    coeff.set(part,offset);offset+=part.length;
  }
  const [,births,total]=new Uint32Array(head,0,3);
  const pad=new Float32Array(head,12,1)[0],pose=new Float32Array(head,16);
  const bricks=dims[0]*dims[1]*dims[2];
  const bend=new Uint8Array(warm?0:s);
  const [X,Y,Z]=dims,stride=X*Y;
  const table=new Int8Array(bricks).fill(-2);
  const signs=new Int8Array(sign.buffer,sign.byteOffset,sign.length),wet=new Uint32Array(nb+1);
  wet[0]=nb;
  const factor=meta.factor,f1=factor-1,wideNb=meta.wide*nb;
  const rough=new Int32Array(nb);
  let nr=0,yMin=Y,yMax=-1;
  const groups=sign.byteOffset%4?null:new Uint32Array(sign.buffer,sign.byteOffset,Math.floor(sign.length/4));
  for(let i=0,j=0;i<bricks;i++) {
    if(!(i&3)&&groups) {
      const w=groups[i>>2];
      if(w===0x01010101) {i+=3;continue;}
      if(w===0xffffffff) {table[i]=table[i+1]=table[i+2]=table[i+3]=-1;i+=3;continue;}
    }
    const v=signs[i];
    if(v===1) continue;
    if(v<0) table[i]=-1;
    else if(v===0||v===2) {
      if(v===2) rough[nr++]=j;
      table[i]=0; wet[++j]=i;
      const y=((i/X)|0)%Y;
      if(y<yMin) yMin=y; if(y>yMax) yMax=y;
    }
  }
  for(let i=0;i<nr;i++) for(let c=0,l=rough[i];c<10;c++,l+=nb) {
    const h=l+wideNb,u=coeff[l]|coeff[h]<<8,a=Math.imul(factor,u)+(-(u&1)&f1);
    coeff[l]=a; coeff[h]=a>>8;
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
  const vel=new Int8Array(motion.buffer,motion.byteOffset,motion.length),flow=new Int8Array(bricks*4),words=new Int32Array(flow.buffer);
  let t=bricks;
  for(let y=0,idx=0;y<Y;y++) for(let z=0,nz=0;z<Z;z++) {
    let at=X*(y+Y*z),left=0,corner=0;
    const end=idx+X,hasUp=nz;
    nz=0;
    if(!hasUp) {
      const stop=end-4;
      while(idx<=stop&&!(motion[idx]|motion[idx+1]|motion[idx+2]|motion[idx+3])) {idx+=4;at+=4;}
      while(idx<end&&!motion[idx]) {idx++;at++;}
    }
    for(;idx<end;idx++,at++) {
      const code=motion[idx],up=hasUp?words[at-stride]:0;
      if(!code) {
        if(up===corner) {if(left) words[at]=left; continue;}
        if(left===corner) {words[at]=left=up; corner=up; nz|=up; continue;}
        if(!left&&!up) {corner=0; continue;}
      }
      const o=code*3;
      let dx=D[o],dy=D[o+1],dz=D[o+2];
      if(dx===127) dx=vel[t++];
      if(dy===127) dy=vel[t++];
      if(dz===127) dz=vel[t++];
      if(up===corner||left===corner) {
        const v=up===corner?left:up;
        dx+=v; dy+=v>>8; dz+=v>>16;
      } else {
        dx+=med(left<<24>>24,up<<24>>24,corner<<24>>24);
        dy+=med(left<<16>>24,up<<16>>24,corner<<16>>24);
        dz+=med(left<<8>>24,up<<8>>24,corner<<8>>24);
      }
      words[at]=left=(dx&255)|((dy&255)<<8)|((dz&255)<<16);
      nz|=left; corner=up;
    }
  }
  if(t!==vel.length) throw Error('Invalid wave flow');
  const speed=new Int8Array(q.buffer,q.byteOffset+births*4,births*3),born=new Float32Array(births*8);
  for(let i=0,j=0,code=0,x=0,y=0,z=0;i<births;i++,j+=8) {
    code=(code+(q[i]|q[births+i]<<8|q[births*2+i]<<16|q[births*3+i]<<24))|0;
    born[j]=coord[part3(code)]; born[j+1]=coord[part3(code>>>1)]; born[j+2]=coord[part3(code>>>2)];
    x=(x+speed[i])<<24>>24; y=(y+speed[births+i])<<24>>24; z=(z+speed[births*2+i])<<24>>24;
    born[j+4]=x/4; born[j+5]=y/4; born[j+6]=z/4; born[j+7]=q[births*7+i];
  }
  const far2=warm?null:distances2(table,dims,yMin,yMax);
  const flags=warm?null:markFlags(table,far2,words,dims);
  const buffers=[pose.buffer,bend.buffer,table.buffer,wet.buffer,coeff.buffer,flow.buffer,born.buffer];
  if(!warm) buffers.push(far2.buffer,flags.buffer);
  postMessage({gen:g,k,births,total,pad,pose,bend,table,wet,coeff,flow,far2,flags,born},buffers);
}
async function drain() {
  if(decoding) return;
  decoding=true;
  let slot=0,next=null,nextG=0;
  const start=({k,warm})=>prepare(k,gen,slot,warm);
  try {
    while(queue.length||next) {
      const g=next?nextG:gen,cur=next??start(queue.shift());
      next=null;
      let res;
      try {res=await cur;} catch(e) {if(g===gen&&e?.name!=='AbortError') postMessage({gen:g,error:e?.message||String(e)}); continue;}
      if(!res||g!==gen) continue;
      slot^=1;
      if(queue.length) {nextG=g;next=start(queue.shift());}
      try {decodeFrame(res);} catch(e) {if(g===gen) postMessage({gen:g,error:e?.message||String(e)});}
    }
  } finally {decoding=false;}
}
onmessage=({data})=>{
  if(data.meta) {initMeta(data.meta);delete meta.packed;}
  else if(data.chunk!==undefined) {if(!chunks.has(data.chunk)) chunks.set(data.chunk,data.data?{data:Promise.resolve(data.data),stop:new AbortController(),done:true}:null);}
  else if(data.shapesGz) decodeShapes(data.shapesGz).catch(e=>postMessage({shapesError:e?.message||'The shape file is damaged'}));
  else if(data.shapes) retry(()=>fetch(data.shapes).then(r=>{if(!r.ok) throw Error('Could not load shapes3.gz');return r.arrayBuffer();})).then(decodeShapes).catch(e=>postMessage({shapesError:e?.message||'Could not load shapes3.gz'}));
  else if(data.base) {
    fetch(data.base+'frames.json',{cache:'no-cache'}).then(async r=>{
      if(!r.ok) throw Error('Wave data is missing. Build it with bake/pack.py first.');
      initMeta({...await r.json(),base:data.base});
      postMessage({meta});
    }).catch(e=>postMessage({error:e?.message||String(e)}));
  } else if(!data.frames) {
    if(data.expand) lookahead=AHEAD;
    if(!gen||data.gen===gen) {prefetch=data.prefetch;if(meta) more(!prefetch);}
  } else {
    if(data.prefetch!==undefined) prefetch=data.prefetch;
    through=data.warmTo===undefined?-1:meta.table[data.warmEnd??data.warmTo+1][0];
    const changed=data.gen!==gen;
    if(changed) {
      gen=data.gen; queue.length=0; misses=0; reading=undefined;
      wakeGen?.();
    }
    for(const k of data.frames) queue.push({k,warm:k<data.warmTo});
    if(changed) {
      if(data.frames.length) ahead(meta.table[data.frames[0]][0],true);
      else more(true);
    }
    drain();
  }
};
