import * as code from './shaders.js?v=20261225b';

const {UNIFORM,STORAGE,COPY_DST,COPY_SRC,MAP_WRITE}=GPUBufferUsage;
const {TEXTURE_BINDING:T,STORAGE_BINDING:W,RENDER_ATTACHMENT:R,COPY_DST:D}=GPUTextureUsage;
const transient='TRANSIENT_ATTACHMENT' in GPUTextureUsage?GPUTextureUsage.TRANSIENT_ATTACHMENT:0;
const f32to16=(src,dst)=>{
  const u=new Uint32Array(src.buffer,src.byteOffset,src.length);
  for(let i=0;i<u.length;i++) {
    const x=u[i],s=(x>>>16)&0x8000,a=x&0x7fffffff;
    if(a>=0x477fe000) dst[i]=s|0x7bff;
    else if(a<0x38800000) {
      if(a<0x33000000) dst[i]=s;
      else {const sh=126-(a>>>23);dst[i]=s|((((a&0x7fffff)|0x800000)+(1<<(sh-1)))>>>sh);}
    } else dst[i]=s|((a-0x38000000+0xfff+((a>>>13)&1))>>>13);
  }
  return dst;
};

export async function renderer(canvas,meta,sky,shapes,adapter) {
  let timing,f32f,halfStore,directSettle,half,f16,dev,ctx,format,dead=false,oom=false;
  const errors=[],levels=8;
  const cleanup=()=>{if(dead) return; dead=true; Promise.resolve(sky).then(s=>s?.close?.(),()=>{}); Promise.resolve(meta).catch(()=>{}); Promise.resolve(shapes).catch(()=>{}); dev?.destroy();};
  try {
    adapter=await (adapter!==undefined?adapter:navigator.gpu?.requestAdapter({powerPreference:'high-performance'}));
    if(!adapter) throw Error('WebGPU adapter unavailable. Use a current browser and a recent GPU.');
    timing=adapter.features.has('timestamp-query');
    f32f=adapter.features.has('float32-filterable');
    const tier1=adapter.features.has('texture-formats-tier1');
    const rwTex=navigator.gpu?.wgslLanguageFeatures?.has('readonly_and_readwrite_storage_textures')??false;
    halfStore=tier1||f32f;
    directSettle=f32f&&rwTex;
    half=tier1?'r16float':f32f?'r32float':'r16float';
    f16=adapter.features.has('shader-f16')&&new URLSearchParams(location.search).get('f16')!=='0';
    const devP=adapter.requestDevice({
      requiredFeatures:['float32-filterable','texture-formats-tier1','timestamp-query','rg11b10ufloat-renderable',...(f16?['shader-f16']:[])].filter(f=>adapter.features.has(f)),
      requiredLimits:{
        maxStorageBufferBindingSize:adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize:adapter.limits.maxBufferSize,
        maxTextureDimension2D:adapter.limits.maxTextureDimension2D,
      },
    }).then(d=>dead?(d.destroy(),null):(dev=d));
    [dev,meta]=await Promise.all([devP,meta]);
    dev.onuncapturederror=e=>{if(dead) {e.preventDefault();return;} if(errors.length<64) errors.push(e.error.message);console.error(e.error.message);if(typeof GPUOutOfMemoryError!=='undefined'&&e.error instanceof GPUOutOfMemoryError) oom=true;};
    ctx=canvas.getContext('webgpu');
    if(!ctx) throw Error('WebGPU canvas context unavailable.');
    format=navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({device:dev,format,alphaMode:'opaque'});
  } catch(e) {cleanup();throw e;}

  const field=meta.field,blocks=field.map(v=>v/8),fine=field.map(v=>v/2);
  const bricks=blocks[0]*blocks[1]*blocks[2];
  const buffer=(size,usage)=>dev.createBuffer({size,usage});
  const tex=(size,format,usage)=>dev.createTexture({size,format,usage,dimension:size.length>2?'3d':'2d'});
  const linear=dev.createSampler({minFilter:'linear',magFilter:'linear',mipmapFilter:'linear',addressModeU:'clamp-to-edge'});
  const wrap=dev.createSampler({minFilter:'linear',magFilter:'linear',mipmapFilter:'linear',addressModeU:'repeat'});
  const n3=meta.bend,bodies=meta.bodies.length;

  const halfUsage=halfStore?T|W:T|D;
  const phiBpr=(field[0]*2+255)&~255,foamBpr=(fine[0]*2+255)&~255;
  const phiStage=halfStore?null:buffer(phiBpr*field[1]*field[2],STORAGE|COPY_SRC);
  const foamStage=halfStore?null:buffer(foamBpr*fine[1]*fine[2],STORAGE|COPY_SRC);
  const slots=[0,1].map(()=>({
    k:-1,
    gen:0,
    phi:tex(field,half,halfUsage),
    flow:tex(blocks,'rgba8snorm',T|D),
  }));
  const tableB=buffer(bricks*4,STORAGE|COPY_DST);
  let dataB=null;
  const phi=tex(field,half,halfUsage),far=tex(blocks,'rg8uint',T|D),flow=tex(blocks,'rgba8snorm',T|W);
  const bendT=tex([n3,n3,n3*bodies],f32f?'rgba32float':'rgba16float',T|D);
  const foamT=tex(fine,half,halfUsage);
  const cells=buffer(fine[0]*fine[1]*fine[2]*4,STORAGE|COPY_DST);
  const capacity=1<<21;
  const drops=buffer(capacity*32,STORAGE);
  const aliveBits=buffer((capacity>>5)*4,STORAGE|COPY_DST);
  const seen=buffer(16+capacity*4,STORAGE|COPY_DST|GPUBufferUsage.INDIRECT);
  dev.queue.writeBuffer(seen,0,new Uint32Array([0,1,0,0]));
  const births=buffer(4096*32,STORAGE|COPY_DST);

  const count=1.6e6;

  const [L,H,B]=meta.tank;
  const sun=[.43208,.6811,-.5911],power=[8.30,7.70,6.80],ambient=[1.38,1.88,2.74];
  const shift=[-sun[0]/sun[1]*H,-sun[2]/sun[1]*H],m=.7;
  const x0=Math.min(0,shift[0])-m,x1=L+Math.max(0,shift[0])+m,z0=Math.min(0,shift[1])-m,z1=B+Math.max(0,shift[1])+m;
  const LX=1280,LZ=Math.round(LX*(z1-z0)/(x1-x0)/8)*8;
  const G=meta.tank.map(v=>Math.round(v*Math.cbrt(12960/(L*H*B)))*4);
  const landSize=LX*LZ*4,glowSize=G[0]*G[1]*G[2]*4;
  const land=buffer(landSize*2,STORAGE|COPY_DST),glow=buffer(glowSize*2,STORAGE|COPY_DST);
  const landBpr=(LX*2+255)&~255,glowBpr=(G[0]*2+255)&~255;
  const landStage=directSettle?null:buffer(landBpr*LZ,STORAGE|COPY_SRC);
  const glowStage=directSettle?null:buffer(glowBpr*G[1]*G[2],STORAGE|COPY_SRC);
  const landT=tex([LX,LZ],directSettle?'r32float':'r16float',directSettle?T|W:T|D),glowT=tex(G,directSettle?'r32float':'r16float',directSettle?T|W:T|D);

  const V=GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT|GPUShaderStage.COMPUTE;
  const g0=dev.createBindGroupLayout({entries:[
    {binding:0,visibility:V,buffer:{type:'uniform'}},
    {binding:1,visibility:V,sampler:{}},
    ...[2,4,5,6].map(binding=>({binding,visibility:V,texture:{viewDimension:'3d'}})),
    {binding:3,visibility:V,texture:{viewDimension:'3d',sampleType:'uint'}},
  ]});
  const scene=new Float32Array(100+24*bodies),sceneB=buffer(scene.byteLength,UNIFORM|COPY_DST);
  const C=GPUShaderStage.COMPUTE,FV=GPUShaderStage.FRAGMENT|GPUShaderStage.VERTEX;
  const layout=(visibility,entries)=>dev.createBindGroupLayout({entries:entries.map((e,binding)=>({binding,visibility,...e}))});
  const rw={buffer:{type:'storage'}},ro={buffer:{type:'read-only-storage'}},un={buffer:{type:'uniform'}},t2={texture:{}},t2u={texture:{sampleType:'unfilterable-float'}},t3={texture:{viewDimension:'3d'}},sm={sampler:{}};
  const gBlend=layout(C,[un,sm,t3,t3,t3,t3,ro,ro,halfStore?{storageTexture:{access:'write-only',format:half,viewDimension:'3d'}}:rw,{storageTexture:{access:'write-only',format:'rgba8snorm',viewDimension:'3d'}}]);
  const gFoam=layout(C,[un,rw,ro,rw,rw,rw,ro]),gPhoton=layout(C,[rw,rw,un]);
  const gMain=layout(FV,[t2,sm,t3,t2,t3]),gSpray=layout(FV,[ro,ro]),gResolve=layout(FV,[t2,t2u,t2,sm]),gTracer=layout(C,[un,rw,ro]),gPoint=layout(FV,[ro,t2u,ro,ro,t3]);
  const shared=code.shared(meta);
  const module=(...s)=>dev.createShaderModule({code:s.join('\n')});
  const pipe=(l)=>dev.createPipelineLayout({bindGroupLayouts:l});
  const track=p=>window.loader.track('shaders',p);
  const compute=(module,entryPoint,l='auto',constants)=>track(dev.createComputePipelineAsync({layout:l==='auto'?l:pipe(l),compute:{module,entryPoint,constants}}));
  const draw=(module,l,targets,entry='fs',extra={})=>track(dev.createRenderPipelineAsync({
    layout:l==='auto'?l:pipe(l),vertex:{module,entryPoint:'vs'},fragment:{module,entryPoint:entry,targets},primitive:{topology:'triangle-list'},...extra}));
  const f16Head=f16?'enable f16;\nalias hf=f16;\nalias h3=vec3<f16>;':'alias hf=f32;\nalias h3=vec3f;';
  const mBlend=module(code.blend(halfStore?half:null,phiBpr>>2)),mMain=module(f16Head,shared,code.main),mFoam=module(shared,code.foam),mSettle=module(code.settle(directSettle?null:{LX,LZ,landStride:landBpr>>2,G,glowStride:glowBpr>>2})),mBloom=module(code.bloom),mShrink=module(code.shrink);
  const rg11=dev.features.has('rg11b10ufloat-renderable')?'rg11b10ufloat':'rgba16float';
  const hdr={format:'rgba16float'},bloomFmt={format:rg11};
  let pShrinkP=track(dev.createRenderPipelineAsync({layout:'auto',vertex:{module:mShrink},fragment:{module:mShrink,targets:[{format:'rgba8unorm-srgb'}]}}));
  let skyUp=Promise.resolve(sky).then(img=>{
    if(dead) {img?.close?.();return;}
    const skyT=dev.createTexture({size:[img.width,img.height],format:'rgba8unorm-srgb',mipLevelCount:levels,usage:T|D|R});
    try {dev.queue.copyExternalImageToTexture({source:img},{texture:skyT},[img.width,img.height]);} finally {img?.close?.();}
    return skyT;
  });
  let skyReady=Promise.all([pShrinkP,skyUp]).then(([pShrink,skyT])=>{
    if(dead||!skyT) return;
    const enc=dev.createCommandEncoder(),view=baseMipLevel=>skyT.createView({baseMipLevel,mipLevelCount:1});
    for(let i=1;i<levels;i++) {
      const pass=enc.beginRenderPass({colorAttachments:[{view:view(i),loadOp:'clear',storeOp:'store'}]});
      pass.setPipeline(pShrink);
      pass.setBindGroup(0,dev.createBindGroup({layout:pShrink.getBindGroupLayout(0),entries:[{binding:0,resource:view(i-1)}]}));
      pass.draw(3); pass.end();
    }
    dev.queue.submit([enc.finish()]); return skyT;
  });
  const shapeExt=[];
  let shapeReady=Promise.resolve(shapes).then(s=>{
    if(dead) return;
    const bn=meta.grain,nS=s.length/bn**3,shapeT=tex([bn,bn,s.length/bn/bn],'r16float',T|D);
    dev.queue.writeTexture({texture:shapeT},s,{bytesPerRow:bn*2,rowsPerImage:bn},[bn,bn,s.length/bn/bn]);
    for(let k=0;k<nS;k++) {
      const at=k*bn**3;
      let ex=0,ey=0,ez=0;
      for(let z=0;z<bn;z+=2) for(let y=0;y<bn;y+=2) for(let x=0;x<bn;x+=2) {
        const v=s[at+x+bn*(y+bn*z)];
        if(v>=0x8000||v<=0x2800) {
          ex=Math.max(ex,Math.abs(((x+.5)/bn*2-1)*meta.half));
          ey=Math.max(ey,Math.abs(((y+.5)/bn*2-1)*meta.half));
          ez=Math.max(ez,Math.abs(((z+.5)/bn*2-1)*meta.half));
        }
      }
      shapeExt.push([ex+.035,ey+.035,ez+.035]);
    }
    return shapeT;
  });
  const [pDecode,pFlow,pFillPhi,pBlend,pSpawn,pEmit,pAdvance,pGather,pPhoton,pGround,pVolume,pMain,pSpray,pResolve,pDown,pUp,pShow,skyT,shapeT]=await Promise.all([
    compute(module(code.decode(meta,halfStore?half:null,phiBpr>>2)),'main'),
    compute(mBlend,'flow',[gBlend]),compute(mBlend,'fill',[gBlend]),compute(mBlend,'main',[gBlend]),
    compute(mFoam,'spawn',[g0,gFoam]),compute(mFoam,'emit',[g0,gFoam]),compute(mFoam,'advance',[g0,gFoam]),compute(module(code.gather(halfStore?half:null,fine,foamBpr>>2)),'main'),
    compute(module(shared,code.photons),'main',[g0,gPhoton],{LX,LZ,GX:G[0],GY:G[1],GZ:G[2]}),
    compute(mSettle,'ground'),compute(mSettle,'volume'),
    draw(mMain,[g0,gMain],[hdr,{format:'r16float'}],'wet',{depthStencil:{format:'depth32float',depthCompare:'always',depthWriteEnabled:true}}),
    draw(module(shared,code.spray),[g0,gSpray],[{...hdr,blend:{color:{srcFactor:'one',dstFactor:'one-minus-src-alpha'},alpha:{srcFactor:'zero',dstFactor:'one'}}},{format:'r16float',writeMask:0}],
      'fs',{depthStencil:{format:'depth32float',depthCompare:'less-equal',depthWriteEnabled:false}}),
    draw(module(shared,code.resolve),[g0,gResolve],[hdr]),
    draw(mBloom,'auto',[bloomFmt],'down'),
    draw(mBloom,'auto',[{...bloomFmt,blend:{color:{srcFactor:'one',dstFactor:'one'},alpha:{srcFactor:'zero',dstFactor:'one'}}}],'up'),
    draw(module(code.show),'auto',[{format}]),
    skyReady,shapeReady,
  ]).catch(e=>{cleanup();throw e;});
  if(oom) {cleanup();throw Error('Not enough graphics memory for this scene.');}
  pShrinkP=skyUp=skyReady=shapeReady=sky=shapes=adapter=null;
  let pMainFast=pMain;
  draw(module(f16Head,shared,code.mainFast),[g0,gMain],[hdr,{format:'r16float'}],'wet',{depthStencil:{format:'depth32float',depthCompare:'always',depthWriteEnabled:true}}).then(p=>{pMainFast=p;},()=>{});
  const group=(layout,...r)=>dev.createBindGroup({layout,entries:r.map((v,binding)=>({binding,resource:v}))});
  const buf=buffer=>({buffer});
  const farView=far.createView(),shapeView=shapeT.createView(),bendView=bendT.createView();
  const group0Slot=[0,1].map(i=>group(g0,buf(sceneB),linear,slots[i].phi.createView(),farView,slots[i].flow.createView(),shapeView,bendView));
  const group0Mix=group(g0,buf(sceneB),linear,phi.createView(),farView,flow.createView(),shapeView,bendView);
  let activeGroup0=group0Mix;

  const rank=buffer(2048,STORAGE|COPY_DST);
  {
    const sum=i=>(i&7)+(i>>3&7)+(i>>6);
    const order=Array.from({length:512},(_,i)=>i).sort((a,b)=>sum(a)-sum(b)||a-b);
    const r=new Uint32Array(512);
    order.forEach((v,i)=>r[v]=i);
    dev.queue.writeBuffer(rank,0,r);
  }
  const mixB=buffer(32,UNIFORM|COPY_DST),stepB=buffer(32,UNIFORM|COPY_DST),settleB=buffer(16,UNIFORM|COPY_DST),showB=buffer(16,UNIFORM|COPY_DST);
  const mixU32=new Uint32Array(8),mixF32=new Float32Array(mixU32.buffer);
  mixF32[1]=1/meta.fps; mixF32[2]=meta.voxel;
  const stepU32=new Uint32Array(8),stepF32=new Float32Array(stepU32.buffer);
  const activeB=buffer((bricks+1)*4,STORAGE|COPY_DST),fillB=buffer((bricks+1)*4,STORAGE|COPY_DST);
  const activeArr=new Uint32Array(bricks),fillArr=new Uint32Array(bricks);
  const farBuf=new Uint8Array(bricks*2),phiState=new Int8Array(bricks),bfsQ=new Int32Array(bricks);
  const [BX,BY,BZ]=blocks,BXY=BX*BY;
  function repairFar2(qLen) {
    for(let dir=0;dir<2;dir++) for(let h=0,t=qLen;h<t;) {
      const u=bfsQ[h++],nd=farBuf[u*2+dir]+1;
      if(nd>=255) continue;
      const q=(u/BX)|0,x=u-q*BX,z=(q/BY)|0,y=q-z*BY;
      const x0=x>0?x-1:0,x1=x+1<BX?x+1:BX-1;
      const y0=dir?(y>0?y-1:0):y,y1=dir?y:(y+1<BY?y+1:BY-1);
      const z0=z>0?z-1:0,z1=z+1<BZ?z+1:BZ-1;
      for(let cz=z0;cz<=z1;cz++) for(let cy=y0,zo=cz*BXY;cy<=y1;cy++) for(let cx=x0,v=zo+cy*BX+x0,vi=v*2+dir;cx<=x1;cx++,v++,vi+=2)
        if(farBuf[vi]>nd) {farBuf[vi]=nd; bfsQ[t++]=v;}
    }
  }
  const flowWG=blocks.map(v=>Math.ceil(v/4)),fineWG=fine.map(v=>Math.ceil(v/4)),gWG=G.map(v=>v/4);
  const showF32=new Float32Array(4),settleF32=new Float32Array(4);
  const tableBytes=bricks*4,flowBpr=(blocks[0]*4+255)&~255;
  const mkStage=sz=>({buf:dev.createBuffer({size:sz,usage:MAP_WRITE|COPY_SRC,mappedAtCreation:true}),size:sz,mapped:true});
  const stageRing=[];
  const blendGroups=[0,1].map(i=>group(gBlend,buf(mixB),linear,slots[i].phi.createView(),slots[i^1].phi.createView(),
    slots[i].flow.createView(),slots[i^1].flow.createView(),buf(activeB),buf(fillB),halfStore?phi.createView():buf(phiStage),flow.createView()));
  const wet=buffer(4+bricks*4,STORAGE|COPY_DST);
  const foamG=group(gFoam,buf(stepB),buf(drops),buf(births),buf(cells),buf(seen),buf(aliveBits),buf(wet));
  const gatherG=group(pGather.getBindGroupLayout(0),buf(cells),halfStore?foamT.createView():buf(foamStage));
  const photonG=group(gPhoton,buf(land),buf(glow),buf(settleB));
  const groundG=dev.createBindGroup({layout:pGround.getBindGroupLayout(0),entries:[{binding:0,resource:buf(land)},{binding:2,resource:directSettle?landT.createView():buf(landStage)},{binding:4,resource:buf(settleB)}]});
  const volumeG=dev.createBindGroup({layout:pVolume.getBindGroupLayout(0),entries:[{binding:1,resource:buf(glow)},{binding:3,resource:directSettle?glowT.createView():buf(glowStage)},{binding:4,resource:buf(settleB)}]});
  const sprayG=group(gSpray,buf(drops),buf(seen));
  const mainG=group(gMain,skyT.createView(),wrap,foamT.createView(),landT.createView(),glowT.createView());
  let dots,pDry,pTracer,pPoint,pFly,tracerG;
  function ensureDry() {
    if(dots) return;
    dots=buffer(count*16,STORAGE|COPY_DST);
    const mPoint=module(shared,code.points);
    pDry=dev.createRenderPipeline({layout:pipe([g0,gMain]),vertex:{module:mMain,entryPoint:'vs'},fragment:{module:mMain,entryPoint:'fs',targets:[hdr,{format:'r16float'}],constants:{WATER:0}}});
    pTracer=dev.createComputePipeline({layout:pipe([g0,gTracer]),compute:{module:module(shared,code.tracers),entryPoint:'main'}});
    [pPoint,pFly]=['vs','fly'].map(entryPoint=>dev.createRenderPipeline({layout:pipe([g0,gPoint]),vertex:{module:mPoint,entryPoint},fragment:{module:mPoint,entryPoint:'fs',targets:[hdr]},depthStencil:{format:'depth32float',depthCompare:'greater',depthWriteEnabled:true}}));
    tracerG=group(gTracer,buf(stepB),buf(dots),buf(wet));
    if(targets) targets.points=group(gPoint,buf(dots),targets.dv,buf(drops),buf(seen),glowT.createView());
  }
  const cellVolume=L*H*B/(G[0]*G[1]*G[2]);
  const photonArea=(x1-x0)*(z1-z0)/(LX*LZ*2)*sun[1];

  let size=[0,0],targets,flip=0,head=0,last,counter=0,still=0,fluid=true,fresh=4,radius=.024,brightness=1;
  function resize(w,h,ow,oh) {
    if(canvas.width!==size[2]||canvas.height!==size[3]) still=0;
    if(!(Number.isFinite(w)&&Number.isFinite(h)&&Number.isFinite(ow)&&Number.isFinite(oh)&&w>0&&h>0&&ow>0&&oh>0)) return;
    const maxDim=dev.limits.maxTextureDimension2D,max8=maxDim&~7;
    w=Math.min(max8,Math.max(8,Math.round(w/8)*8));
    h=Math.min(max8,Math.max(8,Math.round(h/8)*8));
    ow=Math.min(maxDim,Math.max(1,Math.round(ow)));
    oh=Math.min(maxDim,Math.max(1,Math.round(oh)));
    if(w===size[0]&&h===size[1]&&ow===size[2]&&oh===size[3]) return;
    const made=[],mk=(s,f,u)=>{const t=tex(s,f,u);made.push(t);return t;};
    let next;
    try {
      const color=mk([w,h],'rgba16float',T|R),depth=mk([w,h],'r16float',T|R),near=mk([w,h],'depth32float',R|transient);
      const history=[0,1].map(()=>mk([ow,oh],'rgba16float',T|R));
      const glare=[];
      for(let i=1;i<=6;i++) glare.push(mk([Math.max(1,ow>>i),Math.max(1,oh>>i)],rg11,T|R));
      const v=glare.map(t=>t.createView()),hv=history.map(t=>t.createView());
      next={color,depth,near,nv:near.createView(),history,glare,v,hv,cv:color.createView(),dv:depth.createView()};
      if(dots) next.points=group(gPoint,buf(dots),next.dv,buf(drops),buf(seen),glowT.createView());
      next.resolve=[0,1].map(i=>group(gResolve,next.cv,next.dv,hv[1-i],linear));
      next.down=[...hv,...v.slice(0,-1)].map(s=>group(pDown.getBindGroupLayout(0),s,linear));
      next.up=v.slice(1).map(s=>group(pUp.getBindGroupLayout(0),s,linear));
      next.show=[0,1].map(i=>group(pShow.getBindGroupLayout(0),hv[i],linear,v[0],buf(showB)));
      const att=(view,loadOp='clear')=>({view,loadOp,storeOp:'store'}),nearAtt={view:next.nv,depthClearValue:0,depthLoadOp:'clear',depthStoreOp:'discard'};
      next.mainDesc={colorAttachments:[att(next.cv),att(next.dv)],depthStencilAttachment:nearAtt,timestampWrites:undefined};
      next.dryDesc={colorAttachments:[att(next.cv),att(next.dv)],timestampWrites:undefined};
      next.pointsDesc={colorAttachments:[att(next.cv,'load')],depthStencilAttachment:nearAtt,timestampWrites:undefined};
      next.resolveDesc=hv.map(view=>({colorAttachments:[att(view)],timestampWrites:undefined}));
      next.downDesc=v.map(view=>({colorAttachments:[att(view)]}));
      next.upDesc=v.slice(0,-1).map(view=>({colorAttachments:[att(view,'load')]}));
      next.showDesc={colorAttachments:[att(null)]};
    } catch(e) {
      for(const t of made) t.destroy();
      throw e;
    }
    const old=targets;
    targets=next;
    size=[w,h,ow,oh];
    if(old) for(const t of [old.color,old.depth,old.near,...old.history,...old.glare]) t.destroy();
    still=0; last=undefined;
  }

  function load(f) {
    const s=slots[f.k&1];
    if(s.k===f.k) return;
    s.k=f.k; s.gen++; s.far2=f.far2; s.flags=f.flags; s.table=f.table; s.frame={pad:f.pad,pose:f.pose,bend:f.bend};
    if(!dataB||f.coeff.byteLength>dataB.size) {
      const old=dataB;
      dataB=buffer(Math.max(4,Math.ceil(f.coeff.byteLength*1.15/4)*4),STORAGE|COPY_DST);
      for(const slot of slots) slot.group=undefined;
      if(old) dev.queue.onSubmittedWorkDone().then(()=>old.destroy(),()=>{});
    }
    s.group??=group(pDecode.getBindGroupLayout(0),buf(wet),buf(tableB),buf(dataB),buf(rank),halfStore?s.phi.createView():buf(phiStage));
    const flowOff=(tableBytes+f.wet.byteLength+255)&~255,coeffOff=flowOff+flowBpr*blocks[1]*blocks[2];
    const need=coeffOff+f.coeff.byteLength;
    let st=stageRing.find(c=>c.mapped);
    if(st&&st.size<need) {st.buf.destroy();st=stageRing[stageRing.indexOf(st)]=mkStage(Math.ceil(need*1.15/4)*4);}
    else if(!st&&stageRing.length<2) {st=mkStage(Math.ceil(need*1.15/4)*4);stageRing.push(st);}
    const enc=dev.createCommandEncoder();
    if(st) {
      const ab=st.buf.getMappedRange(0,need);
      new Int32Array(ab,0,bricks).set(f.table);
      new Uint32Array(ab,tableBytes,f.wet.length).set(f.wet);
      const dst=new Uint32Array(ab,flowOff),src=new Uint32Array(f.flow.buffer,f.flow.byteOffset,bricks);
      const rw=blocks[0],sw=flowBpr>>2,rows=blocks[1]*blocks[2];
      if(rw===sw) dst.set(src);
      else for(let r=0,s0=0,d0=0;r<rows;r++,s0+=rw,d0+=sw) dst.set(src.subarray(s0,s0+rw),d0);
      new Uint8Array(ab,coeffOff,f.coeff.byteLength).set(f.coeff);
      st.buf.unmap(); st.mapped=false;
      enc.copyBufferToBuffer(st.buf,0,tableB,0,tableBytes);
      enc.copyBufferToBuffer(st.buf,tableBytes,wet,0,f.wet.byteLength);
      enc.copyBufferToBuffer(st.buf,coeffOff,dataB,0,f.coeff.byteLength);
      enc.copyBufferToTexture({buffer:st.buf,offset:flowOff,bytesPerRow:flowBpr,rowsPerImage:blocks[1]},{texture:s.flow},blocks);
    } else {
      dev.queue.writeBuffer(tableB,0,f.table);
      dev.queue.writeBuffer(wet,0,f.wet);
      dev.queue.writeBuffer(dataB,0,f.coeff);
      dev.queue.writeTexture({texture:s.flow},f.flow,{bytesPerRow:blocks[0]*4,rowsPerImage:blocks[1]},blocks);
    }
    const pass=enc.beginComputePass();
    pass.setPipeline(pDecode);
    pass.setBindGroup(0,s.group);
    pass.dispatchWorkgroups(...blocks);
    pass.end();
    if(!halfStore) {
      enc.copyBufferToTexture({buffer:phiStage,bytesPerRow:phiBpr,rowsPerImage:field[1]},{texture:s.phi},field);
      phiState.fill(0); blendKey=''; blendState='';
    }
    dev.queue.submit([enc.finish()]);
    if(st) st.buf.mapAsync(GPUMapMode.WRITE).then(()=>{if(dead) st.buf.destroy(); else st.mapped=true;},()=>{});
  }
  const has=k=>slots[k&1].k===k;
  const bend=new Float32Array(n3**3*bodies*4),bend16=f32f?null:new Uint16Array(bend.length),poseBuf=new Float64Array(15);
  const writeBend=src=>f32f
    ?dev.queue.writeTexture({texture:bendT},src,{bytesPerRow:n3*16,rowsPerImage:n3},[n3,n3,n3*bodies])
    :dev.queue.writeTexture({texture:bendT},f32to16(src,bend16),{bytesPerRow:n3*8,rowsPerImage:n3},[n3,n3,n3*bodies]);
  const g=meta.gravity??0;
  let farKey='',blendKey='',blendState='',lastActive=0,lastBendKey='',poseFullKey='';
  function pose(aSlot,bSlot,f,time,isWarm) {
    const a=aSlot.frame,b=bSlot.frame;
    scene[63]=time;
    scene[72]=a.pad+(b.pad-a.pad)*f;
    meta.gates.forEach((g,n)=>{
      const v=Math.min(1,Math.max(0,(time-g.start)/g.time));
      scene.set([g.from,g.to,g.top*(1-v*v*v*(10-15*v+6*v*v))],88+n*4);
    });
    if(isWarm) return;
    const pKey=`${aSlot.k}:${aSlot.gen}:${bSlot.k}:${bSlot.gen}:${f}:${time}`;
    if(poseFullKey===pKey) return;
    poseFullKey=pKey;
    const n3c=n3**3,singleA=f<1e-5||bSlot===aSlot,singleB=!singleA&&f>1-1e-5;
    scene[71]=0;
    meta.bodies.forEach((body,n)=>{
      const at=100+n*24,p=poseBuf;
      for(let i=0;i<15;i++) p[i]=a.pose[n*15+i]+(b.pose[n*15+i]-a.pose[n*15+i])*f;
      const [a0,a1,a2,b0,b1,b2,c0,c1,c2]=p;
      const det=a0*(b1*c2-b2*c1)-b0*(a1*c2-a2*c1)+c0*(a1*b2-a2*b1);
      const early=Math.max(Math.min(0,time-body.start),g?body.v[1]/g:-1e3);
      const c=[0,1,2].map(i=>p[9+i]+body.v[i]*early);
      c[1]-=g*early*early/2;
      let ex,ey,ez;
      if(body.shape===3) {const r=0.5+0.002/body.size+0.005; ex=ey=ez=r;}
      else {
        const se=shapeExt[body.shape],baseOff=n*n3c*4,pad=0.002/body.size;
        const sa=singleB?b.bend:a.bend,sb=singleA?a.bend:b.bend;
        let bx=0,by=0,bz=0;
        for(let i=baseOff,end=baseOff+n3c*4;i<end;i+=4) {
          const x=Math.max(Math.abs(sa[i]),Math.abs(sb[i]));
          const y=Math.max(Math.abs(sa[i+1]),Math.abs(sb[i+1]));
          const z=Math.max(Math.abs(sa[i+2]),Math.abs(sb[i+2]));
          if(x>bx) bx=x; if(y>by) by=y; if(z>bz) bz=z;
        }
        ex=se[0]+bx+pad; ey=se[1]+by+pad; ez=se[2]+bz+pad;
      }
      scene.set([(b1*c2-c1*b2)/det,(c0*b2-b0*c2)/det,(b0*c1-c0*b1)/det,ex],at);
      scene.set([(c1*a2-a1*c2)/det,(a0*c2-c0*a2)/det,(c0*a1-a0*c1)/det,ey],at+4);
      scene.set([(a1*b2-b1*a2)/det,(b0*a2-a0*b2)/det,(a0*b1-b0*a1)/det,ez],at+8);
      const reach=!g&&early<-1.6?0:body.size*meta.reach[body.shape];
      if(reach&&c[1]+reach>H) scene[71]=1;
      scene.set([...c,body.size,p[12],p[13],p[14],reach],at+12);
      scene.set([...body.color,body.shape],at+20);
    });
    if(f<1e-5||bSlot===aSlot) {
      const bKey=`S:${aSlot.k}:${aSlot.gen}`;
      if(lastBendKey!==bKey) {
        lastBendKey=bKey;
        writeBend(a.bend);
      }
    } else if(f>1-1e-5) {
      const bKey=`S:${bSlot.k}:${bSlot.gen}`;
      if(lastBendKey!==bKey) {
        lastBendKey=bKey;
        writeBend(b.bend);
      }
    } else {
      const bKey=`M:${aSlot.k}:${aSlot.gen}:${bSlot.k}:${bSlot.gen}:${f}`;
      if(lastBendKey!==bKey) {
        lastBendKey=bKey;
        for(let i=0;i<bend.length;i++) bend[i]=a.bend[i]+(b.bend[i]-a.bend[i])*f;
        writeBend(bend);
      }
    }
  }
  function advance(enc,k,f,dt,spawn,isWarm=false) {
    const a=slots[k&1],b=has(k+1)?slots[(k+1)&1]:a;
    const fEff=b===a?0:f;
    const bypassA=fEff<1e-5,bypassB=!bypassA&&fEff>1-1e-5,bypassed=bypassA||bypassB;
    pose(a,b,fEff,(k+f)/meta.fps,isWarm);
    const n=spawn?spawn.births:0;
    const copies=n?Math.max(1,Math.min(14,Math.round(spawn.total/(n*2.6)))):1;
    const weight=n?Math.max(1,spawn.total/(n*copies)):1;
    let doEmit=false;
    if(dt>0) {
      emitAcc+=dt;
      if(emitAcc>=1/meta.fps-1e-6) {
        emitAcc=Math.min(emitAcc-1/meta.fps,1/meta.fps);
        doEmit=true;
      }
    }
    const emitN=doEmit?2560:0;
    stepF32[0]=dt; stepU32[1]=n; stepU32[2]=copies; stepU32[3]=head; stepU32[4]=capacity; stepU32[5]=counter*7919+k; stepU32[6]=dt||fresh?count:0; stepF32[7]=weight;
    dev.queue.writeBuffer(stepB,0,stepU32);
    if(n) dev.queue.writeBuffer(births,0,spawn.born);
    let pass;
    if(bypassed) {
      const slot=bypassB?b:a;
      activeGroup0=group0Slot[bypassB?(k+1)&1:k&1];
      if(!isWarm) {
        const fk=`S:${slot.k}:${slot.gen}`;
        if(farKey!==fk) {
          farKey=fk;
          dev.queue.writeTexture({texture:far},slot.far2,{bytesPerRow:BX*2,rowsPerImage:BY},blocks);
        }
      }
    } else {
      activeGroup0=group0Mix;
      const fk=`M:${a.k}:${a.gen}:${b.k}:${b.gen}`;
      const bk=`${a.k}:${a.gen}:${b.k}:${b.gen}`;
      const bs=`${bk}:${fEff}`;
      const needFar=!isWarm&&farKey!==fk;
      const needBlend=blendState!==bs;
      const needScan=needBlend&&blendKey!==bk;
      let nFill=0;
      if(needFar&&needScan) {
        farKey=fk; blendKey=bk;
        const a2=a.far2,b2=b.far2,at=a.table,bt=b.table,fa=a.flags,fb=b.flags;
        let na=0,nf=0,nq=0;
        for(let i=0,i2=0;i<bricks;i++,i2+=2) {
          const m0=Math.min(a2[i2],b2[i2]),m1=Math.min(a2[i2+1],b2[i2+1]),d=Math.min(m0,m1);
          farBuf[i2]=m0; farBuf[i2+1]=m1;
          if(d<=2) {
            activeArr[na++]=i;
            phiState[i]=0;
            if(d>0&&(at[i]!==bt[i]||(d===1&&(((fa[i]&1)&&(fb[i]&2))||(((fa[i]|fb[i])&4)!==0))))) {
              farBuf[i2]=0; farBuf[i2+1]=0; bfsQ[nq++]=i;
            }
          } else {
            const st=at[i];
            if(st!==bt[i]) {farBuf[i2]=0; farBuf[i2+1]=0; bfsQ[nq++]=i;}
            if(phiState[i]!==st) {
              phiState[i]=st;
              fillArr[nf++]=(i<<1)|(st===-2?1:0);
            }
          }
        }
        if(nq) repairFar2(nq);
        dev.queue.writeTexture({texture:far},farBuf,{bytesPerRow:BX*2,rowsPerImage:BY},blocks);
        lastActive=na; nFill=nf;
        if(na) dev.queue.writeBuffer(activeB,0,activeArr,0,na);
        if(nf) dev.queue.writeBuffer(fillB,0,fillArr,0,nf);
      } else {
        if(needFar) {
          farKey=fk;
          const a2=a.far2,b2=b.far2,at=a.table,bt=b.table,fa=a.flags,fb=b.flags;
          let nq=0;
          for(let i=0,i2=0;i<bricks;i++,i2+=2) {
            const m0=Math.min(a2[i2],b2[i2]),m1=Math.min(a2[i2+1],b2[i2+1]),d=Math.min(m0,m1);
            farBuf[i2]=m0; farBuf[i2+1]=m1;
            if(d>0&&(at[i]!==bt[i]||(d===1&&(((fa[i]&1)&&(fb[i]&2))||(((fa[i]|fb[i])&4)!==0))))) {
              farBuf[i2]=0; farBuf[i2+1]=0; bfsQ[nq++]=i;
            }
          }
          if(nq) repairFar2(nq);
          dev.queue.writeTexture({texture:far},farBuf,{bytesPerRow:BX*2,rowsPerImage:BY},blocks);
        }
        if(needScan) {
          blendKey=bk;
          const a2=a.far2,b2=b.far2,at=a.table;
          let na=0,nf=0;
          for(let i=0,i2=0;i<bricks;i++,i2+=2) {
            const d=Math.min(a2[i2],b2[i2],a2[i2+1],b2[i2+1]);
            if(d<=2) {
              activeArr[na++]=i;
              phiState[i]=0;
            } else {
              const st=at[i];
              if(phiState[i]!==st) {
                phiState[i]=st;
                fillArr[nf++]=(i<<1)|(st===-2?1:0);
              }
            }
          }
          lastActive=na; nFill=nf;
          if(na) dev.queue.writeBuffer(activeB,0,activeArr,0,na);
          if(nf) dev.queue.writeBuffer(fillB,0,fillArr,0,nf);
        }
      }
      if(needBlend) {
        blendState=bs;
        mixF32[0]=fEff; mixU32[3]=lastActive; mixU32[4]=nFill;
        dev.queue.writeBuffer(mixB,0,mixU32);
        pass=enc.beginComputePass();
        pass.setBindGroup(0,blendGroups[k&1]);
        pass.setPipeline(pFlow);
        pass.dispatchWorkgroups(...flowWG);
        if(nFill) {
          pass.setPipeline(pFillPhi);
          pass.dispatchWorkgroups(Math.min(256,nFill),Math.ceil(nFill/256));
        }
        if(lastActive) {
          pass.setPipeline(pBlend);
          pass.dispatchWorkgroups(Math.min(256,lastActive),Math.ceil(lastActive/256));
        }
        pass.end();
        if(!halfStore) enc.copyBufferToTexture({buffer:phiStage,bytesPerRow:phiBpr,rowsPerImage:field[1]},{texture:phi},field);
      }
    }
    if(dt>0||n||resetDrops) {
      resetDrops=false;
      enc.clearBuffer(cells);
      enc.clearBuffer(seen,0,4);
      pass=enc.beginComputePass();
      pass.setBindGroup(0,activeGroup0);
      pass.setBindGroup(1,foamG);
      if(n) {
        pass.setPipeline(pSpawn);
        pass.dispatchWorkgroups(64,Math.ceil(n*copies/4096));
      }
      if(emitN) {
        pass.setPipeline(pEmit);
        pass.dispatchWorkgroups(emitN/64);
      }
      if(n||emitN) head=(head+n*copies+emitN)%capacity;
      pass.setPipeline(pAdvance);
      pass.dispatchWorkgroups(256,Math.ceil(capacity/65536));
      pass.setPipeline(pGather);
      pass.setBindGroup(0,gatherG);
      pass.dispatchWorkgroups(halfStore?fineWG[0]:Math.ceil((fine[0]>>1)/4),fineWG[1],fineWG[2]);
      pass.end();
      if(!halfStore) enc.copyBufferToTexture({buffer:foamStage,bytesPerRow:foamBpr,rowsPerImage:fine[1]},{texture:foamT},fine);
    }
    if(!fluid&&(dt>0||fresh)) {
      if(clearDots) {enc.clearBuffer(dots);clearDots=false;}
      pass=enc.beginComputePass();
      pass.setPipeline(pTracer);
      pass.setBindGroup(0,activeGroup0);
      pass.setBindGroup(1,tracerG);
      pass.dispatchWorkgroups(256,Math.ceil(count/65536));
      pass.end();
    }
    fresh=Math.max(0,fresh-1);
  }
  let resetDrops=false,clearDots=false,slice=-1,water,clean=0,emitAcc=0;
  function reset() {
    const enc=dev.createCommandEncoder();
    enc.clearBuffer(aliveBits);
    if(dots) enc.clearBuffer(dots);
    resetDrops=true;
    clearDots=false;
    emitAcc=0;
    slice=-1;
    enc.clearBuffer(seen,0,4);
    dev.queue.submit([enc.finish()]);
    head=0;
    still=0;
    fresh=4;
    last=undefined;
    phiState.fill(0);
    farKey=''; blendKey=''; blendState=''; lastBendKey=''; poseFullKey='';
  }
  scene.set([L,H,B,meta.lo,...field,meta.voxel,...sun,0,...power,0,...ambient,0],52);
  scene.set([0,meta.ramp[0],meta.ramp[1],meta.half,x0,z0,x1-x0,z1-z0],72);
  scene.set([0,16/(2*meta.voxel)**3,0,96],84);
  function warm(k,dt,spawn) {
    scene.set([0,++counter,0,meta.dx],80);
    const enc=dev.createCommandEncoder();
    advance(enc,k,0,dt,spawn,true);
    dev.queue.writeBuffer(sceneB,0,scene);
    dev.queue.submit([enc.finish()]);
  }
  const query=timing&&dev.createQuerySet({type:'timestamp',count:8}),stamps=timing&&buffer(64,GPUBufferUsage.QUERY_RESOLVE|COPY_SRC),read=timing&&buffer(64,GPUBufferUsage.MAP_READ|COPY_DST);
  const twDescs=timing?[0,1,2,3].map(i=>({querySet:query,beginningOfPassWriteIndex:i*2,endOfPassWriteIndex:i*2+1})):null;
  const photonPassDesc={timestampWrites:undefined};
  let reading=false,ms={},best={};
  const names=['photons','trace','spray','resolve'];
  const halton=(i,b)=>{let f=1,r=0;for(;i;i=Math.floor(i/b)) {f/=b;r+=f*(i%b);}return r;};
  function render({k,f,dt,spawn,view,fade,frozen,shutter,measure}) {
    if(!targets||canvas.width<1||canvas.height<1) {still=0;return;}
    counter++;
    still=frozen&&(fluid||!fresh)?still+1:0;
    if(still>=100) return;
    const [w,h]=size,j=still>1?(still-2)%96+1:counter%32+1;
    const jitter=fluid||still?1:0,jx=(halton(j,2)-.5)*jitter,jy=(halton(j,3)-.5)*jitter;
    const tan=Math.tan(view.fov/2),tx=tan*w/h;
    scene.set([...view.eye,last?1:0],0);
    scene.set(view.right.map(v=>v*tx),4); scene[7]=jx;
    scene.set(view.up.map(v=>v*tan),8); scene[11]=jy;
    scene.set([...view.front,2*tan/h],12);
    const e=view.eye,dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
    const row=(v,s)=>[v[0]*s,v[1]*s,v[2]*s,-dot(v,e)*s];
    const a=row(view.right,1/tx),b=row(view.up,1/tan),c=row(view.front,1);
    const proj=[];
    for(let i=0;i<4;i++) proj.push(a[i],b[i],c[i],c[i]);
    scene.set(last??proj,32);
    scene.set(proj,16);
    last=proj;
    scene.set([w,h,h/(2*tan),dt],48);
    scene.set([radius,counter,shutter,meta.dx],80);
    scene.set([fluid?0:.75,16/(2*meta.voxel)**3,still>1?1:0,96],84);
    showF32[0]=canvas.width; showF32[1]=canvas.height; showF32[2]=.48*brightness; showF32[3]=fade;
    dev.queue.writeBuffer(showB,0,showF32);
    const enc=dev.createCommandEncoder();
    measure=measure&&query&&!reading;
    if(dt||fresh||!scene[3]) advance(enc,k,f,dt,spawn);
    dev.queue.writeBuffer(sceneB,0,scene);
    clean=slice>=0&&water===k+f?clean+1:0;
    water=k+f;
    const photons=clean<=40;
    if(photons) {
      const slot=Math.max(0,slice),layers=slice<0?2:1;
      const keep=slice<0?0:clean?1-1/clean:-1/3;
      settleF32[0]=1/1024/2; settleF32[1]=photonArea/8192/cellVolume/sun[1]; settleF32[2]=keep; settleF32[3]=slot;
      dev.queue.writeBuffer(settleB,0,settleF32);
      enc.clearBuffer(land,slot*landSize,layers*landSize);
      enc.clearBuffer(glow,slot*glowSize,layers*glowSize);
      photonPassDesc.timestampWrites=measure?twDescs[0]:undefined;
      const pass=enc.beginComputePass(photonPassDesc);
      pass.setPipeline(pPhoton);
      pass.setBindGroup(0,activeGroup0); pass.setBindGroup(1,photonG);
      pass.dispatchWorkgroups(LX/8,LZ/8,layers);
      slice=1-slot;
      pass.setPipeline(pGround); pass.setBindGroup(0,groundG);
      pass.dispatchWorkgroups(directSettle?LX/8:Math.ceil((LX>>1)/8),LZ/8);
      pass.setPipeline(pVolume); pass.setBindGroup(0,volumeG);
      pass.dispatchWorkgroups(directSettle?gWG[0]:Math.ceil((G[0]>>1)/4),gWG[1],gWG[2]);
      pass.end();
      if(!directSettle) {
        enc.copyBufferToTexture({buffer:landStage,bytesPerRow:landBpr,rowsPerImage:LZ},{texture:landT},[LX,LZ]);
        enc.copyBufferToTexture({buffer:glowStage,bytesPerRow:glowBpr,rowsPerImage:G[1]},{texture:glowT},G);
      }
    } else ms.photons=0;
    const t=targets;
    flip^=1;
    const firstDesc=fluid?t.mainDesc:t.dryDesc;
    firstDesc.timestampWrites=measure?twDescs[1]:undefined;
    let pass=enc.beginRenderPass(firstDesc);
    pass.setPipeline(fluid?(still===0&&fresh===0&&scene[3]>0.5?pMainFast:pMain):pDry); pass.setBindGroup(0,activeGroup0); pass.setBindGroup(1,mainG); pass.draw(3);
    if(fluid) {
      pass.setPipeline(pSpray); pass.setBindGroup(1,sprayG); pass.drawIndirect(seen,0);
    }
    pass.end();
    if(!fluid) {
      t.pointsDesc.timestampWrites=measure?twDescs[2]:undefined;
      pass=enc.beginRenderPass(t.pointsDesc);
      pass.setBindGroup(0,activeGroup0); pass.setBindGroup(1,t.points);
      pass.setPipeline(pPoint); pass.draw(3*count);
      pass.setPipeline(pFly); pass.drawIndirect(seen,0); pass.end();
    }
    const rDesc=t.resolveDesc[flip];
    rDesc.timestampWrites=measure?twDescs[3]:undefined;
    pass=enc.beginRenderPass(rDesc);
    pass.setPipeline(pResolve); pass.setBindGroup(0,activeGroup0); pass.setBindGroup(1,t.resolve[flip]); pass.draw(3); pass.end();
    for(let i=0;i<t.downDesc.length;i++) {
      pass=enc.beginRenderPass(t.downDesc[i]);
      pass.setPipeline(pDown); pass.setBindGroup(0,t.down[i?i+1:flip]); pass.draw(3); pass.end();
    }
    for(let i=t.upDesc.length-1;i>=0;i--) {
      pass=enc.beginRenderPass(t.upDesc[i]);
      pass.setPipeline(pUp); pass.setBindGroup(0,t.up[i]); pass.draw(3); pass.end();
    }
    t.showDesc.colorAttachments[0].view=ctx.getCurrentTexture().createView();
    pass=enc.beginRenderPass(t.showDesc);
    t.showDesc.colorAttachments[0].view=null;
    pass.setPipeline(pShow); pass.setBindGroup(0,t.show[flip]); pass.draw(3); pass.end();
    if(measure) {
      enc.resolveQuerySet(query,0,8,stamps,0);
      enc.copyBufferToBuffer(stamps,0,read,0,64);
    }
    dev.queue.submit([enc.finish()]);
    if(measure) {
      const merged=fluid,hadPhotons=photons;
      reading=true;
      read.mapAsync(GPUMapMode.READ).then(()=>{
        try {
          const q=new BigInt64Array(read.getMappedRange());
          for(let i=0;i<4;i++) {
            if(!hadPhotons&&i===0) continue;
            if(merged&&i===2) {ms.spray=0;continue;}
            const v=Number(q[i*2+1]-q[i*2])/1e6,n=names[i];
            if(v>0) {ms[n]=v;best[n]=Math.min(best[n]??1e9,v);}
          }
        } finally {
          reading=false;
          if(read.mapState==='mapped') read.unmap();
        }
      }).catch(()=>{reading=false;});
    }
  }
  function look(v) {
    const flipMode='fluid' in v&&v.fluid!==fluid;
    const nextRadius=v.radius??radius;
    if(flipMode) {fluid=v.fluid;fresh=4;if(!fluid) ensureDry();if(dots) clearDots=true;}
    if(flipMode||nextRadius!==radius) {radius=nextRadius;last=undefined;}
    brightness=v.brightness??brightness;
    still=0;
  }
  return {dev,count,look,errors,load,has,reset,warm,resize,render,redraw(){if(still>=100) still=98;},scene,get ms(){return ms;},get best(){return best;}};
}
