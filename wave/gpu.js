import * as code from './shaders.js?v=20261231a';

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
    half=!tier1&&f32f?'r32float':'r16float';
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
  const phiStage=halfStore?null:buffer(phiBpr*field[1]*field[2],STORAGE|COPY_SRC|COPY_DST);
  const slots=[0,1].map(()=>({
    k:-1,
    gen:0,
    phi:tex(field,half,halfUsage),
    flow:tex(blocks,'rgba8snorm',T|D),
    tableBuf:buffer((bricks+3)&~3,STORAGE|COPY_DST),
  }));
  const fills=new Int32Array(bricks+1),tableB=buffer((bricks+1)*4,STORAGE|COPY_DST);
  const farBpr=(blocks[0]*2+255)&~255;
  const farStage=buffer(farBpr*blocks[1]*blocks[2],STORAGE|COPY_SRC);
  const farTmpA=buffer(bricks*4,STORAGE),farTmpB=buffer(bricks*4,STORAGE);
  const phiStateB=buffer(bricks*4,STORAGE|COPY_DST),listsB=buffer(bricks*8,STORAGE);
  const blendArgs=buffer(32,STORAGE|COPY_DST|GPUBufferUsage.INDIRECT),blendArgsInit=new Uint32Array([0,64,1,0,0,64,1,0]);
  const farU=buffer(16,UNIFORM|COPY_DST),farU32=new Uint32Array(4);
  const phi=tex(field,half,halfUsage),far=tex(blocks,'rg8uint',T|D),flow=tex(blocks,'rgba8snorm',T|W);
  const bendT=tex([n3,n3,n3*bodies],f32f?'rgba32float':'rgba16float',T|D);
  const foamT=tex(fine,half,halfUsage);
  const tiles=halfStore?buffer((1+2*bricks)*4,STORAGE|COPY_DST):null;
  const gatherArgs=halfStore?buffer(12,STORAGE|COPY_DST|GPUBufferUsage.INDIRECT):null;
  if(gatherArgs) dev.queue.writeBuffer(gatherArgs,0,new Uint32Array([0,32,1]));

  const [L,H,B]=meta.tank;
  const sun=[.43208,.6811,-.5911],power=[6.64,6.16,5.44],ambient=[1.38,1.88,2.74];
  const shift=[-sun[0]/sun[1]*H,-sun[2]/sun[1]*H],m=.7;
  const x0=Math.min(0,shift[0])-m,x1=L+Math.max(0,shift[0])+m,z0=Math.min(0,shift[1])-m,z1=B+Math.max(0,shift[1])+m;
  const LX=1280,LZ=Math.round(LX*(z1-z0)/(x1-x0)/8)*8;
  const G=meta.tank.map(v=>Math.round(v*Math.cbrt(12960/(L*H*B)))*4);
  const landSize=LX*LZ*4,glowSize=G[0]*G[1]*G[2]*4;
  const land=buffer(landSize*2,STORAGE|COPY_DST),glow=buffer(glowSize*2,STORAGE|COPY_DST);
  const landBpr=(LX*2+255)&~255,glowBpr=(G[0]*2+255)&~255;
  const cellBytes=(fine[0]*fine[1]*fine[2]+(halfStore?bricks:0))*4;
  const foamOff=(cellBytes+255)&~255,foamBytes=foamBpr*fine[1]*fine[2];
  const landBytes=landBpr*LZ,glowBytes=glowBpr*G[1]*G[2],settleBytes=directSettle?0:landBytes+glowBytes;
  const cells=phiStage??buffer(Math.max(cellBytes,settleBytes),STORAGE|COPY_DST|(directSettle?0:COPY_SRC));
  const settleBuf=settleBytes<=cells.size?cells:buffer(settleBytes,STORAGE|COPY_SRC);
  let dataB=halfStore?cells:null;
  const landT=tex([LX,LZ],directSettle?'r32float':'r16float',directSettle?T|W:T|D),glowT=tex(G,directSettle?'r32float':'r16float',directSettle?T|W:T|D);

  const V=GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT|GPUShaderStage.COMPUTE;
  const g0=dev.createBindGroupLayout({entries:[
    {binding:0,visibility:V,buffer:{type:'uniform'}},
    {binding:1,visibility:V,sampler:{}},
    ...[2,4,5,6].map(binding=>({binding,visibility:V,texture:{viewDimension:'3d'}})),
    {binding:3,visibility:V,texture:{viewDimension:'3d',sampleType:'uint'}},
  ]});
  const scene=new Float32Array(96+24*bodies),sceneB=buffer(scene.byteLength,UNIFORM|COPY_DST);
  const C=GPUShaderStage.COMPUTE,FV=GPUShaderStage.FRAGMENT|GPUShaderStage.VERTEX;
  const layout=(visibility,entries)=>dev.createBindGroupLayout({entries:entries.map((e,binding)=>({binding,visibility,...e}))});
  const rw={buffer:{type:'storage'}},ro={buffer:{type:'read-only-storage'}},un={buffer:{type:'uniform'}},t2={texture:{}},t2u={texture:{sampleType:'unfilterable-float'}},t3={texture:{viewDimension:'3d'}},sm={sampler:{}};
  const gBlend=layout(C,[un,sm,t3,t3,t3,t3,ro,ro,halfStore?{storageTexture:{access:'write-only',format:half,viewDimension:'3d'}}:rw,{storageTexture:{access:'write-only',format:'rgba8snorm',viewDimension:'3d'}}]);
  const gFarX=layout(C,[un,ro,ro,t3,t3,rw]),gFarZ=layout(C,[ro,rw]),gFarY=layout(C,[un,ro,ro,rw,rw,rw,rw]);
  const gFoam=layout(C,[un,rw,ro,rw,rw,rw,ro]),gPhoton=layout(C,[rw,rw,un]);
  const gDamp=layout(C,[rw]),gTile=layout(C,[rw]);
  const gMain=layout(C,[t2,sm,t3,t2,t3,ro,ro,{storageTexture:{access:'write-only',format:'rgba16float'}},{storageTexture:{access:'write-only',format:'r32float'}}]);
  const gSpray=dev.createBindGroupLayout({entries:[
    {binding:0,visibility:FV,...ro},
    {binding:1,visibility:FV,...ro},
    {binding:2,visibility:GPUShaderStage.FRAGMENT,...t2u},
  ]}),gResolve=layout(FV,[t2,t2u,t2,sm]);
  const wx=Math.ceil(L*16),wy=Math.ceil((meta.glass??H)*16),wz=Math.ceil(B*16);
  const damp=buffer(wx*(wz+2*wy)*4,STORAGE|COPY_DST);
  const shared=code.shared(meta);
  const module=(...s)=>dev.createShaderModule({code:s.join('\n')});
  const pipe=(l)=>dev.createPipelineLayout({bindGroupLayouts:l});
  const track=p=>window.loader.track('shaders',p);
  const compute=(module,entryPoint,l='auto',constants)=>track(dev.createComputePipelineAsync({layout:l==='auto'?l:pipe(l),compute:{module,entryPoint,constants}}));
  const draw=(module,l,targets,entry='fs',extra={})=>track(dev.createRenderPipelineAsync({
    layout:l==='auto'?l:pipe(l),vertex:{module,entryPoint:'vs'},fragment:{module,entryPoint:entry,targets},primitive:{topology:'triangle-list'},...extra}));
  const f16Head=f16?'enable f16;\nalias hf=f16;\nalias h3=vec3<f16>;':'alias hf=f32;\nalias h3=vec3f;';
  const mBlend=module(code.blend(halfStore?half:null,phiBpr>>2,bricks)),mFarX=module(code.far(meta,farBpr>>2)),mFarZ=module(code.farZ(meta)),mFarY=module(code.farY(meta,farBpr>>2)),mMain=module(f16Head,shared,code.main),mTile=module(shared,code.tileClassify),mFoam=module(shared,code.foam(halfStore)),mSettle=module(code.settle(directSettle?null:{LX,LZ,landStride:landBpr>>2,G,glowStride:glowBpr>>2})),mBloom=module(code.bloom),mShrink=module(code.shrink);
  const rg11=dev.features.has('rg11b10ufloat-renderable')?'rg11b10ufloat':'rgba16float';
  const hdr={format:'rgba16float'},bloomFmt={format:rg11};
  let pShrinkP=draw(mShrink,'auto',[{format:'rgba8unorm-srgb'}]);
  let skyUp=Promise.resolve(sky).then(img=>{
    if(dead) {img?.close?.();return;}
    const skyT=dev.createTexture({size:[img.width,img.height],format:'rgba8unorm-srgb',mipLevelCount:levels,usage:T|D|R});
    try {dev.queue.copyExternalImageToTexture({source:img},{texture:skyT},[img.width,img.height]);} finally {img?.close?.();}
    return skyT;
  });
  const capacity=1<<21;
  const sprayReady=skyUp.then(async ()=>{
    if(dead) return;
    await dev.queue.onSubmittedWorkDone();
    if(dead) return;
    dev.pushErrorScope('out-of-memory');
    const drops=buffer(capacity*24,STORAGE);
    const aliveBits=buffer((capacity>>5)*4,STORAGE|COPY_DST);
    const seen=buffer(16+capacity*4,STORAGE|COPY_DST|GPUBufferUsage.INDIRECT);
    const births=buffer(4096*32,STORAGE|COPY_DST);
    if(await dev.popErrorScope()) oom=true;
    return {drops,aliveBits,seen,births};
  });
  let skyReady=Promise.all([pShrinkP,skyUp]).then(([pShrink,skyT])=>{
    if(dead||!skyT) return;
    const enc=dev.createCommandEncoder(),view=baseMipLevel=>skyT.createView({baseMipLevel,mipLevelCount:1});
    let prev=view(0);
    for(let i=1;i<levels;i++) {
      const next=view(i);
      const pass=enc.beginRenderPass({colorAttachments:[{view:next,loadOp:'clear',storeOp:'store'}]});
      pass.setPipeline(pShrink);
      pass.setBindGroup(0,dev.createBindGroup({layout:pShrink.getBindGroupLayout(0),entries:[{binding:0,resource:prev}]}));
      pass.draw(3); pass.end();
      prev=next;
    }
    dev.queue.submit([enc.finish()]); return skyT;
  });
  const shapeExt=[];
  let shapeReady=Promise.resolve(shapes).then(s=>{
    if(dead) return;
    const bn=meta.grain,nS=s.length/bn**3,shapeT=tex([bn,bn,s.length/bn/bn],'r16float',T|D);
    dev.queue.writeTexture({texture:shapeT},s,{bytesPerRow:bn*2,rowsPerImage:bn},[bn,bn,s.length/bn/bn]);
    const extent=Array.from({length:bn},(_,i)=>Math.abs(((i+.5)/bn*2-1)*meta.half));
    for(let k=0;k<nS;k++) {
      let ex=0,ey=0,ez=0;
      for(let z=0;z<bn;z+=2) for(let y=0;y<bn;y+=2) {
        const at=bn*(y+bn*(z+k*bn));
        let x=0,h=(bn-1)&~1;
        while(x<=h&&s[at+x]>0x2800&&s[at+x]<0x8000) x+=2;
        if(x>h) continue;
        while(h>x&&s[at+h]>0x2800&&s[at+h]<0x8000) h-=2;
        ex=Math.max(ex,extent[x],extent[h]);
        ey=Math.max(ey,extent[y]);
        ez=Math.max(ez,extent[z]);
      }
      shapeExt.push([ex+.035,ey+.035,ez+.035]);
    }
    return shapeT;
  });
  const [pDecode,pFarX,pFarZ,pFarY,pFlow,pFillPhi,pBlend,pSpawn,pEmit,pAdvance,pGather,pMark,pPhoton,pGround,pVolume,pDamp,pTile,pMain,pSpray,pResolve,pDown,pUp,pShow,skyT,shapeT,spray]=await Promise.all([
    compute(module(code.decode(meta,halfStore?half:null,phiBpr>>2)),'main'),
    compute(mFarX,'farX',[gFarX]),compute(mFarZ,'main',[gFarZ]),compute(mFarY,'main',[gFarY]),
    compute(mBlend,'flow',[gBlend]),compute(mBlend,'fill',[gBlend]),compute(mBlend,'main',[gBlend]),
    compute(mFoam,'spawn',[g0,gFoam]),compute(mFoam,'emit',[g0,gFoam]),compute(mFoam,'advance',[g0,gFoam]),compute(module(code.gather(halfStore?half:null,fine,foamBpr>>2)),'main'),
    halfStore?compute(module(code.mark(blocks)),'main'):null,
    compute(module(shared,code.photons),'main',[g0,gPhoton],{LX,LZ,GX:G[0],GY:G[1],GZ:G[2]}),
    compute(mSettle,'ground'),compute(mSettle,'volume'),
    compute(module(shared,code.damp),'main',[g0,gDamp]),
    compute(mTile,'main',[g0,gTile]),
    compute(mMain,'wet',[g0,gMain]),
    draw(module(shared,code.spray),[g0,gSpray],[{...hdr,blend:{color:{srcFactor:'one',dstFactor:'one-minus-src-alpha'},alpha:{srcFactor:'zero',dstFactor:'one-minus-src-alpha'}}}],'fs'),
    draw(module(shared,code.resolve),[g0,gResolve],[hdr]),
    draw(mBloom,'auto',[bloomFmt],'down'),
    draw(mBloom,'auto',[{...bloomFmt,blend:{color:{srcFactor:'one',dstFactor:'one'},alpha:{srcFactor:'zero',dstFactor:'one'}}}],'up'),
    draw(module(code.show),'auto',[{format}]),
    skyReady,shapeReady,sprayReady,
  ]).catch(e=>{cleanup();throw e;});
  if(oom) {cleanup();throw Error('Not enough graphics memory for this scene.');}
  pShrinkP=skyUp=skyReady=shapeReady=sky=shapes=adapter=null;
  let pMainFast=pMain;
  compute(module(f16Head,code.shared(meta,true),code.mainFast),'wet',[g0,gMain]).then(p=>{pMainFast=p;},()=>{});
  const group=(layout,...r)=>dev.createBindGroup({layout,entries:r.map((v,binding)=>({binding,resource:v}))});
  const buf=buffer=>({buffer});
  const farView=far.createView(),shapeView=shapeT.createView(),bendView=bendT.createView();
  for(const s of slots) {s.phiView=s.phi.createView();s.flowView=s.flow.createView();}
  const phiView=phi.createView(),flowView=flow.createView(),foamView=foamT.createView(),landView=landT.createView(),glowView=glowT.createView();
  const group0Slot=[0,1].map(i=>group(g0,buf(sceneB),linear,slots[i].phiView,farView,slots[i].flowView,shapeView,bendView));
  const group0Mix=group(g0,buf(sceneB),linear,phiView,farView,flowView,shapeView,bendView);
  let activeGroup0=group0Mix;

  const rank=buffer(2048,STORAGE|COPY_DST);
  {
    const sum=i=>(i&7)+(i>>3&7)+(i>>6);
    const order=Array.from({length:512},(_,i)=>i).sort((a,b)=>sum(a)-sum(b)||a-b);
    const r=new Uint32Array(512);
    order.forEach((v,i)=>r[v]=i);
    dev.queue.writeBuffer(rank,0,r);
  }
  const mixB=buffer(16,UNIFORM|COPY_DST),stepB=buffer(32,UNIFORM|COPY_DST),settleB=buffer(16,UNIFORM|COPY_DST),showB=buffer(32,UNIFORM|COPY_DST);
  const mixU32=new Uint32Array(4),mixF32=new Float32Array(mixU32.buffer);
  mixF32[1]=1/meta.fps; mixF32[2]=meta.voxel;
  const stepU32=new Uint32Array(8),stepF32=new Float32Array(stepU32.buffer);
  const phiState=halfStore?null:new Int8Array(bricks);
  const [BX,BY,BZ]=blocks,BXY=BX*BY;
  const overlap=halfStore?0:Math.ceil(Math.max(foamOff+foamBytes,settleBuf===cells?settleBytes:0)/(phiBpr*field[1]*8))*BXY;
  function copyPhi(enc,texture,now,prev) {
    let first=0,bottom=0,top=0;
    const copy=end=>{
      if(top>bottom) enc.copyBufferToTexture({buffer:phiStage,offset:(first*field[1]+bottom)*8*phiBpr,bytesPerRow:phiBpr,rowsPerImage:field[1]},
        {texture,origin:[0,bottom*8,first*8]},[field[0],(top-bottom)*8,(end-first)*8]);
    };
    for(let z=0;z<BZ;z++) {
      const start=z*BXY;
      let i=start,j=start+BXY;
      if(prev) {
        while(i<j&&now[i]<0&&now[i]===prev[i]) i++;
        while(j>i&&now[j-1]<0&&now[j-1]===prev[j-1]) j--;
      }
      const a=Math.floor((i-start)/BX),b=Math.ceil((j-start)/BX);
      if(a!==bottom||b!==top) {copy(z);first=z;bottom=a;top=b;}
    }
    copy(BZ);
  }
  const flowWG=blocks.map(v=>Math.ceil(v/4)),fineWG=[Math.ceil(fine[0]/64),Math.ceil(fine[1]/4),fine[2]],gWG=G.map(v=>v/4);
  const farXWG=Math.ceil((BY*BZ)/64),farZWG=[Math.ceil(BX/8),Math.ceil(BY/8)],farYWG=[Math.ceil(((BX+1)>>1)/8),Math.ceil(BZ/8)];
  const showF32=new Float32Array(8),settleF32=new Float32Array([1/2048,(x1-x0)*(z1-z0)/(LX*LZ*16384)/(L*H*B/(G[0]*G[1]*G[2])),0,0]);
  const flowBpr=(blocks[0]*4+255)&~255;
  const mkStage=sz=>dev.createBuffer({size:sz,usage:MAP_WRITE|COPY_SRC,mappedAtCreation:true});
  const stageRing=[];
  const farXGroups=[0,1].map(i=>group(gFarX,buf(farU),buf(slots[i].tableBuf),buf(slots[i^1].tableBuf),slots[i].flowView,slots[i^1].flowView,buf(farTmpA)));
  const farZGroup=group(gFarZ,buf(farTmpA),buf(farTmpB));
  const farYGroups=[0,1].map(i=>group(gFarY,buf(farU),buf(slots[i].tableBuf),buf(farTmpB),buf(farStage),buf(phiStateB),buf(listsB),buf(blendArgs)));
  const blendGroups=[0,1].map(i=>group(gBlend,buf(mixB),linear,slots[i].phiView,slots[i^1].phiView,
    slots[i].flowView,slots[i^1].flowView,buf(listsB),buf(blendArgs),halfStore?phiView:buf(phiStage),flowView));
  const wet=buffer(4+bricks*4,STORAGE|COPY_DST);
  const {drops,aliveBits,seen,births}=spray;
  dev.queue.writeBuffer(seen,0,new Uint32Array([0,1,0,0]));
  const foamG=group(gFoam,buf(stepB),buf(drops),buf(births),buf(cells),buf(seen),buf(aliveBits),buf(wet));
  const gatherG=group(pGather.getBindGroupLayout(0),{buffer:cells,size:cellBytes},halfStore?foamView:{buffer:phiStage,offset:foamOff,size:foamBytes},...(halfStore?[buf(tiles)]:[]));
  const markG=halfStore?group(pMark.getBindGroupLayout(0),buf(cells),buf(tiles),buf(gatherArgs)):null;
  const photonG=group(gPhoton,buf(land),buf(glow),buf(settleB));
  const groundG=dev.createBindGroup({layout:pGround.getBindGroupLayout(0),entries:[{binding:0,resource:buf(land)},{binding:2,resource:directSettle?landView:{buffer:settleBuf,offset:0,size:landBytes}},{binding:4,resource:buf(settleB)},...(directSettle?[]:[{binding:5,resource:landView}])]});
  const volumeG=dev.createBindGroup({layout:pVolume.getBindGroupLayout(0),entries:[{binding:1,resource:buf(glow)},{binding:3,resource:directSettle?glowView:{buffer:settleBuf,offset:landBytes,size:glowBytes}},{binding:4,resource:buf(settleB)},...(directSettle?[]:[{binding:6,resource:glowView}])]});
  const skyView=skyT.createView();
  const dampG=group(gDamp,buf(damp));

  let size=[0,0],targets,flip=0,head=0,hasLast=false,counter=0,still=0,held=0,fresh=4,tilesValid=false;
  function resize(w,h,ow,oh) {
    if(canvas.width!==size[2]||canvas.height!==size[3]) {still=0;held=0;}
    if(!(Number.isFinite(w)&&Number.isFinite(h)&&Number.isFinite(ow)&&Number.isFinite(oh)&&w>0&&h>0&&ow>0&&oh>0)) return;
    const maxDim=dev.limits.maxTextureDimension2D,max8=maxDim&~7;
    w=Math.min(max8,Math.max(8,Math.round(w/8)*8));
    h=Math.min(max8,Math.max(8,Math.round(h/8)*8));
    ow=Math.min(maxDim,Math.max(1,Math.round(ow)));
    oh=Math.min(maxDim,Math.max(1,Math.round(oh)));
    const sameFrame=w===size[0]&&h===size[1],sameOutput=ow===size[2]&&oh===size[3];
    if(sameFrame&&sameOutput) return;
    const made=[],mk=(s,f,u)=>{const t=tex(s,f,u);made.push(t);return t;};
    const release=list=>{for(const t of list) {try{t.destroy();}catch{}}};
    const att=(view,loadOp='clear')=>({view,loadOp,storeOp:'store'}),next={...targets};
    if(targets&&!sameFrame) release(targets.frame);
    if(targets&&!sameOutput) release(targets.output);
    try {
      if(!sameFrame) {
        const color=mk([w,h],'rgba16float',T|R|W),depth=mk([w,h],'r32float',T|W);
        const colorView=color.createView(),depthView=depth.createView();
        const tw=(w+7)>>3,th=(h+7)>>3,tileInfo=buffer(tw*th*8,STORAGE);
        made.push(tileInfo);
        next.frame=[color,depth,tileInfo];
        next.tw=tw; next.th=th;
        next.colorView=colorView; next.depthView=depthView;
        next.tileG=group(gTile,buf(tileInfo));
        next.mainG=group(gMain,skyView,wrap,foamView,landView,glowView,buf(damp),buf(tileInfo),colorView,depthView);
        next.sprayG=group(gSpray,buf(drops),buf(seen),depthView);
        next.sprayDesc={colorAttachments:[att(colorView,'load')]};
      }
      if(!sameOutput) {
        const history=[0,1].map(()=>mk([ow,oh],'rgba16float',T|R));
        const glare=[];
        for(let i=1;i<=6;i++) glare.push(mk([Math.max(1,ow>>i),Math.max(1,oh>>i)],rg11,T|R));
        next.output=[...history,...glare];
        const v=glare.map(t=>t.createView()),hv=history.map(t=>t.createView());
        next.down=[...hv,...v.slice(0,-1)].map(s=>group(pDown.getBindGroupLayout(0),s,linear));
        next.up=v.slice(1).map(s=>group(pUp.getBindGroupLayout(0),s,linear));
        next.show=[0,1].map(i=>group(pShow.getBindGroupLayout(0),hv[i],linear,v[0],buf(showB)));
        next.resolveDesc=hv.map(view=>({colorAttachments:[att(view)],timestampWrites:undefined}));
        next.downDesc=v.map(view=>({colorAttachments:[att(view)]}));
        next.upDesc=v.slice(0,-1).map(view=>({colorAttachments:[att(view,'load')]}));
      }
      next.resolve=[0,1].map(i=>group(gResolve,next.colorView,next.depthView,next.resolveDesc[1-i].colorAttachments[0].view,linear));
      next.showDesc={colorAttachments:[att(null)]};
    } catch(e) {
      release(made);
      if(sameFrame) release(targets.frame);
      if(sameOutput) release(targets.output);
      targets=undefined; size=[0,0];
      throw e;
    }
    targets=next;
    size=[w,h,ow,oh];
    still=0; held=0; hasLast=false; tilesValid=false;
  }

  let phiStateValid=false;
  function load(f,extEnc) {
    const s=slots[f.k&1];
    const last=s.table,prev=halfStore?last:(phiStateValid?phiState:null);
    let count=0;
    for(let j=0;j<bricks;j++) {
      const v=f.table[j];
      if(v<0&&(!prev||prev[j]!==v)) fills[++count]=(j<<1)|(v===-2?1:0);
    }
    fills[0]=count;
    const table=fills.subarray(0,count+1);
    const tableBytes=table.byteLength,rawTableBytes=(bricks+3)&~3,needTab=!f.warm;
    s.k=f.warm?-1:f.k; s.gen++; s.table=f.table;
    unpackBend(s,f);
    if(!dataB||f.coeff.byteLength>dataB.size) {
      const old=dataB;
      dataB=buffer(Math.max(4,Math.ceil(f.coeff.byteLength*1.15/4)*4),STORAGE|COPY_DST);
      for(const slot of slots) slot.group=undefined;
      if(old&&old!==cells) dev.queue.onSubmittedWorkDone().then(()=>old.destroy(),()=>{});
    }
    s.group??=group(pDecode.getBindGroupLayout(0),buf(wet),buf(tableB),buf(dataB),buf(rank),halfStore?s.phiView:buf(phiStage));
    const tabOff=(tableBytes+f.wet.byteLength+3)&~3;
    const flowOff=(tabOff+(needTab?rawTableBytes:0)+255)&~255,coeffOff=flowOff+flowBpr*blocks[1]*blocks[2];
    const need=coeffOff+f.coeff.byteLength;
    let st=stageRing.find(c=>c.mapState==='mapped');
    if(st&&st.size<need) {st.destroy();st=stageRing[stageRing.indexOf(st)]=mkStage(Math.ceil(need*1.15/4)*4);}
    else if(!st&&stageRing.length<4) {st=mkStage(Math.ceil(need*1.15/4)*4);stageRing.push(st);}
    const enc=extEnc??dev.createCommandEncoder();
    if(st) {
      const ab=st.getMappedRange(0,need);
      new Int32Array(ab,0,table.length).set(table);
      new Uint32Array(ab,tableBytes,f.wet.length).set(f.wet);
      if(needTab) new Int8Array(ab,tabOff,rawTableBytes).set(f.table.subarray(0,rawTableBytes));
      const rw=blocks[0],sw=flowBpr>>2,rows=blocks[1]*blocks[2];
      const dst=new Uint32Array(ab,flowOff,sw*rows),src=new Uint32Array(f.flow.buffer,f.flow.byteOffset,bricks);
      dst.set(src);
      if(rw!==sw) for(let r=rows-1,s0=r*rw,d0=r*sw;r>0;r--,s0-=rw,d0-=sw) dst.copyWithin(d0,s0,s0+rw);
      new Uint8Array(ab,coeffOff,f.coeff.byteLength).set(f.coeff);
      st.unmap();
      enc.copyBufferToBuffer(st,0,tableB,0,tableBytes);
      enc.copyBufferToBuffer(st,tableBytes,wet,0,f.wet.byteLength);
      if(needTab) enc.copyBufferToBuffer(st,tabOff,s.tableBuf,0,rawTableBytes);
      enc.copyBufferToBuffer(st,coeffOff,dataB,0,f.coeff.byteLength);
      enc.copyBufferToTexture({buffer:st,offset:flowOff,bytesPerRow:flowBpr,rowsPerImage:blocks[1]},{texture:s.flow},blocks);
    } else {
      dev.queue.writeBuffer(tableB,0,table);
      dev.queue.writeBuffer(wet,0,f.wet);
      if(needTab) dev.queue.writeBuffer(s.tableBuf,0,f.table,0,rawTableBytes);
      dev.queue.writeBuffer(dataB,0,f.coeff);
      dev.queue.writeTexture({texture:s.flow},f.flow,{bytesPerRow:blocks[0]*4,rowsPerImage:blocks[1]},blocks);
    }
    const tasks=count+f.wet[0];
    if(tasks) {
      const pass=enc.beginComputePass();
      pass.setPipeline(pDecode);
      pass.setBindGroup(0,s.group);
      pass.dispatchWorkgroups(Math.min(256,tasks),Math.ceil(tasks/256));
      pass.end();
    }
    if(!halfStore) {
      copyPhi(enc,s.phi,f.table,last?.buffer===f.table.buffer?null:last);
      phiState.set(f.table.subarray(0,bricks)); phiState.fill(0,0,overlap); phiStateValid=true;
      enc.clearBuffer(phiStateB); blendKey=''; blendState='';
    }
    if(!extEnc) {
      dev.queue.submit([enc.finish()]);
      if(st) st.mapAsync(GPUMapMode.WRITE).catch(()=>{});
    }
    return st;
  }
  const has=k=>slots[k&1].k===k;
  const bend=new Float32Array(n3**3*bodies*4),bend16=f32f?null:new Uint16Array(bend.length),poseBuf=new Float64Array(15);
  const writeBend=src=>f32f
    ?dev.queue.writeTexture({texture:bendT},src,{bytesPerRow:n3*16,rowsPerImage:n3},[n3,n3,n3*bodies])
    :dev.queue.writeTexture({texture:bendT},f32to16(src,bend16),{bytesPerRow:n3*8,rowsPerImage:n3},[n3,n3,n3*bodies]);
  const g=meta.gravity??0;
  let farKey='',blendKey='',blendState='',lastActive=0,lastFill=0,lastBendKey='',poseFullKey='';
  function unpackBend(s,f) {
    const src=f.bend,n=n3**3,half=src.length/2;
    const frame=s.frame??={bend:new Float32Array(bend.length),bounds:new Float32Array(bodies*3)};
    frame.pad=f.pad; frame.pose=f.pose;
    if(f.warm) return;
    for(let b=0;b<bodies;b++) for(let a=0;a<3;a++) {
      let max=0;
      for(let i=0,j=(b*3+a)*n;i<n;i++,j++) {
        const u=src[j]|src[j+half]<<8;
        max=Math.max(max,u);
        frame.bend[(b*n+i)*4+a]=((u>>>1)^-(u&1))*40/20000;
      }
      frame.bounds[b*3+a]=meta.bodies[b].shape===3?0:((max+1)>>1)*40/20000;
    }
  }
  function pose(aSlot,bSlot,f,time,isWarm) {
    const a=aSlot.frame,b=bSlot.frame;
    scene[63]=time;
    scene[72]=a.pad+(b.pad-a.pad)*f;
    meta.gates.forEach((g,n)=>{
      const v=Math.min(1,Math.max(0,(time-g.start)/g.time));
      scene.set([g.from,g.to,g.top*(1-v*v*v*(10-15*v+6*v*v))],84+n*4);
    });
    if(isWarm) return;
    const pKey=`${aSlot.k}:${aSlot.gen}:${bSlot.k}:${bSlot.gen}:${f}:${time}`;
    if(poseFullKey===pKey) return;
    poseFullKey=pKey;
    const singleA=f<1e-5||bSlot===aSlot,singleB=!singleA&&f>1-1e-5;
    const ma=(singleB?b:a).bounds,mb=(singleA?a:b).bounds;
    scene[71]=0;
    meta.bodies.forEach((body,n)=>{
      const at=96+n*24,p=poseBuf;
      for(let i=0;i<15;i++) p[i]=a.pose[n*15+i]+(b.pose[n*15+i]-a.pose[n*15+i])*f;
      const [a0,a1,a2,b0,b1,b2,c0,c1,c2]=p;
      const det=a0*(b1*c2-b2*c1)-b0*(a1*c2-a2*c1)+c0*(a1*b2-a2*b1);
      const early=Math.max(Math.min(0,time-body.start),g?body.v[1]/g:-1e3);
      const c=[0,1,2].map(i=>p[9+i]+body.v[i]*early);
      c[1]-=g*early*early/2;
      let ex,ey,ez;
      if(body.shape===3) {const r=0.5+0.002/body.size+0.005; ex=ey=ez=r;}
      else {
        const se=shapeExt[body.shape],i=n*3,pad=0.002/body.size;
        ex=se[0]+Math.max(ma[i],mb[i])+pad;
        ey=se[1]+Math.max(ma[i+1],mb[i+1])+pad;
        ez=se[2]+Math.max(ma[i+2],mb[i+2])+pad;
      }
      scene.set([(b1*c2-c1*b2)/det,(c0*b2-b0*c2)/det,(b0*c1-c0*b1)/det,ex],at);
      scene.set([(c1*a2-a1*c2)/det,(a0*c2-c0*a2)/det,(c0*a1-a0*c1)/det,ey],at+4);
      scene.set([(a1*b2-b1*a2)/det,(b0*a2-a0*b2)/det,(a0*b1-b0*a1)/det,ez],at+8);
      const reach=!g&&early<-1.6?0:body.size*meta.reach[body.shape];
      if(reach&&c[1]+reach>H) scene[71]=1;
      scene.set([...c,body.size,p[12],p[13],p[14],reach],at+12);
      scene.set([...body.color,body.shape],at+20);
    });
    if(singleA||singleB) {
      const s=singleB?bSlot:aSlot,bKey=`S:${s.k}:${s.gen}`;
      if(lastBendKey!==bKey) {
        lastBendKey=bKey;
        writeBend(s.frame.bend);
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
  function advance(enc,k,f,dt,spawn,isWarm=false,visible=true) {
    const a=slots[k&1],b=has(k+1)?slots[(k+1)&1]:a;
    const fEff=b===a?0:f;
    const bypassA=fEff<1e-5,bypassB=!bypassA&&fEff>1-1e-5,bypassed=bypassA||bypassB;
    pose(a,b,fEff,(k+f)/meta.fps,isWarm);
    const n=spawn?spawn.births:0;
    const copies=n?Math.max(1,Math.min(14,Math.round(spawn.total/(n*2.6)))):1;
    const weight=n?Math.max(1,spawn.total/(n*copies)):1;
    let emitN=0;
    if(dt>0) {
      emitAcc+=dt;
      if(emitAcc>=1/meta.fps-1e-6) {
        emitAcc=Math.min(emitAcc-1/meta.fps,1/meta.fps);
        emitN=2560;
      }
    }
    let pass;
    const runFar=(slotIdx,mode,needScan,copyTex)=>{
      farU32[0]=mode; farU32[1]=needScan?1:0; farU32[2]=overlap;
      dev.queue.writeBuffer(farU,0,farU32);
      if(needScan) dev.queue.writeBuffer(blendArgs,0,blendArgsInit);
      pass=enc.beginComputePass();
      pass.setPipeline(pFarX); pass.setBindGroup(0,farXGroups[slotIdx]); pass.dispatchWorkgroups(farXWG);
      pass.setPipeline(pFarZ); pass.setBindGroup(0,farZGroup); pass.dispatchWorkgroups(...farZWG);
      pass.setPipeline(pFarY); pass.setBindGroup(0,farYGroups[slotIdx]); pass.dispatchWorkgroups(...farYWG);
      pass.end();
      if(copyTex) enc.copyBufferToTexture({buffer:farStage,bytesPerRow:farBpr,rowsPerImage:BY},{texture:far},blocks);
    };
    if(bypassed) {
      const slotIdx=bypassB?(k+1)&1:k&1,slot=slots[slotIdx];
      activeGroup0=group0Slot[slotIdx];
      if(!isWarm) {
        const fk=`S:${slot.k}:${slot.gen}`;
        if(farKey!==fk) {
          farKey=fk;
          runFar(slotIdx,0,false,true);
        }
      }
    } else {
      activeGroup0=group0Mix;
      const bk=`${a.k}:${a.gen}:${b.k}:${b.gen}`,fk=`M:${bk}`,bs=`${bk}:${fEff}`;
      const needFar=!isWarm&&farKey!==fk,needBlend=blendState!==bs,needScan=needBlend&&(blendKey!==bk||!halfStore);
      if(needFar||needScan) {
        if(needFar) farKey=fk;
        if(needScan) blendKey=bk;
        runFar(k&1,1,needScan,needFar);
      }
      if(needBlend) {
        blendState=bs;
        mixF32[0]=fEff;
        dev.queue.writeBuffer(mixB,0,mixU32);
        pass=enc.beginComputePass();
        pass.setBindGroup(0,blendGroups[k&1]);
        pass.setPipeline(pFlow);
        pass.dispatchWorkgroups(...flowWG);
        if(needScan) {
          pass.setPipeline(pFillPhi);
          pass.dispatchWorkgroupsIndirect(blendArgs,16);
        }
        pass.setPipeline(pBlend);
        pass.dispatchWorkgroupsIndirect(blendArgs,0);
        pass.end();
        if(!halfStore) {
          copyPhi(enc,phi,null,null);
          phiStateValid=false;
        }
      }
    }
    if(dt>0||n||resetDrops) {
      resetDrops=false;
      stepF32[0]=dt; stepU32[1]=n; stepU32[2]=copies; stepU32[3]=head%capacity; stepU32[4]=capacity; stepU32[5]=visible; stepF32[7]=weight;
      dev.queue.writeBuffer(stepB,0,stepU32);
      if(n) dev.queue.writeBuffer(births,0,spawn.born);
      if(visible) {
        enc.clearBuffer(cells,0,cellBytes);
        if(halfStore) {
          enc.clearBuffer(tiles,0,4);
          enc.clearBuffer(gatherArgs,0,4);
        }
        enc.clearBuffer(seen,0,4);
      }
      pass=enc.beginComputePass();
      pass.setBindGroup(0,activeGroup0);
      pass.setBindGroup(1,foamG);
      if(n) {
        pass.setPipeline(pSpawn);
        pass.dispatchWorkgroups(Math.ceil(n*copies/64));
      }
      if(emitN) {
        pass.setPipeline(pEmit);
        pass.dispatchWorkgroups(emitN/64);
      }
      head+=n*copies+emitN;
      if(head) {
        pass.setPipeline(pAdvance);
        pass.dispatchWorkgroups(Math.ceil(Math.min(head,capacity)/256));
      }
      if(visible) {
        if(halfStore) {
          pass.setPipeline(pMark);
          pass.setBindGroup(0,markG);
          pass.dispatchWorkgroups(Math.ceil(bricks/128));
        }
        pass.setPipeline(pGather);
        pass.setBindGroup(0,gatherG);
        if(halfStore) pass.dispatchWorkgroupsIndirect(gatherArgs,0);
        else pass.dispatchWorkgroups(...fineWG);
      }
      pass.end();
      if(visible&&!halfStore) enc.copyBufferToTexture({buffer:phiStage,offset:foamOff,bytesPerRow:foamBpr,rowsPerImage:fine[1]},{texture:foamT},fine);
    }
    if(scene[80]&&k!==lastDamp&&(!isWarm||k%3===0)) {
      if(lastDamp<0) enc.clearBuffer(damp);
      lastDamp=k;
      pass=enc.beginComputePass();
      pass.setPipeline(pDamp);
      pass.setBindGroup(0,activeGroup0); pass.setBindGroup(1,dampG);
      pass.dispatchWorkgroups(Math.ceil(wx/8),Math.ceil((wz+2*wy)/8));
      pass.end();
    }
    fresh=Math.max(0,fresh-1);
  }
  let lastDamp=-1,resetDrops=false,slice=-1,water,clean=0,emitAcc=0;
  function reset() {
    const enc=dev.createCommandEncoder();
    enc.clearBuffer(aliveBits);
    enc.clearBuffer(phiStateB);
    resetDrops=true; lastDamp=-1;
    for(const s of slots) s.k=-1;
    emitAcc=0;
    slice=-1;
    enc.clearBuffer(seen,0,4);
    dev.queue.submit([enc.finish()]);
    head=0;
    still=0;
    fresh=4;
    hasLast=false; tilesValid=false;
    if(phiState) phiState.fill(0);
    phiStateValid=false;
    farKey=''; blendKey=''; blendState=''; lastBendKey=''; poseFullKey='';
  }
  scene.set([L,H,B,meta.lo,...field,meta.voxel,...sun,0,...power,0,...ambient,0,0,meta.ramp[0],meta.ramp[1],0,x0,z0,x1-x0,z1-z0,0,0,0,meta.dx],52);
  function warmFrame(f,dt,visible=true) {
    scene[81]=++counter;
    const enc=dev.createCommandEncoder();
    const st=load(f,enc);
    advance(enc,f.k,0,dt,f,true,visible);
    dev.queue.writeBuffer(sceneB,0,scene);
    dev.queue.submit([enc.finish()]);
    if(st) st.mapAsync(GPUMapMode.WRITE).catch(()=>{});
  }
  function warm(k,dt,spawn,visible=true) {
    scene[81]=++counter;
    const enc=dev.createCommandEncoder();
    advance(enc,k,0,dt,spawn,true,visible);
    dev.queue.writeBuffer(sceneB,0,scene);
    dev.queue.submit([enc.finish()]);
  }
  const query=timing&&dev.createQuerySet({type:'timestamp',count:6}),stamps=timing&&buffer(48,GPUBufferUsage.QUERY_RESOLVE|COPY_SRC),read=timing&&buffer(48,GPUBufferUsage.MAP_READ|COPY_DST);
  const twDescs=timing?[0,1,2].map(i=>({querySet:query,beginningOfPassWriteIndex:i*2,endOfPassWriteIndex:i*2+1})):null;
  const photonPassDesc={timestampWrites:undefined},tracePassDesc={timestampWrites:undefined};
  let reading=false,ms={},best={},offscreen=0;
  const offscreenDone=()=>{offscreen--;};
  const names=['photons','trace','resolve'];
  const halton=(i,b)=>{let f=1,r=0;for(;i;i=Math.floor(i/b)) {f/=b;r+=f*(i%b);}return r;};
  function setUltra(on) {
    if(scene[80]===+on) return;
    scene[80]=+on; lastDamp=-1; slice=-1;
    still=0; hasLast=false; tilesValid=false;
  }
  function render({k,f,dt,spawn,view,fade,frozen,holding,measure,covered}) {
    if(!targets||canvas.width<1||canvas.height<1) {still=0;return;}
    counter++;
    still=frozen?still+1:0;
    held=holding&&hasLast?held+1:0;
    if(still>=100||held>=100) return;
    const [w,h]=size,j=still>1?(still-2)%96+1:counter%32+1;
    const jx=halton(j,2)-.5,jy=halton(j,3)-.5;
    const tan=Math.tan(view.fov/2),tx=tan*w/h;
    scene.set(view.eye,0); scene[3]=hasLast?1:0;
    scene.set(view.right.map(v=>v*tx),4); scene[7]=jx;
    scene.set(view.up.map(v=>v*tan),8); scene[11]=jy;
    scene.set(view.front,12); scene[15]=2*tan/h;
    const e=view.eye,dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
    const row=(v,s)=>[v[0]*s,v[1]*s,v[2]*s,-dot(v,e)*s];
    const a=row(view.right,1/tx),b=row(view.up,1/tan),c=row(view.front,1);
    if(hasLast) scene.copyWithin(32,16,32);
    for(let i=0;i<4;i++) {
      const at=16+i*4;
      scene[at]=a[i]; scene[at+1]=b[i]; scene[at+2]=scene[at+3]=c[i];
    }
    if(!hasLast) scene.copyWithin(32,16,32);
    hasLast=true;
    scene.set([w,h,h/(2*tan),dt],48);
    scene[75]=still>1?1:0;
    scene[81]=counter;
    if(showF32[0]!==canvas.width||showF32[1]!==canvas.height||showF32[3]!==Math.fround(fade)||showF32[4]!==scene[80]) {
      showF32[0]=canvas.width; showF32[1]=canvas.height; showF32[2]=.48; showF32[3]=fade; showF32[4]=scene[80];
      dev.queue.writeBuffer(showB,0,showF32);
    }
    const enc=dev.createCommandEncoder();
    measure=measure&&query&&!reading;
    if(dt||fresh||!scene[3]) advance(enc,k,f,dt,spawn);
    dev.queue.writeBuffer(sceneB,0,scene);
    clean=slice>=0&&water===k+f?clean+1:0;
    water=k+f;
    const photons=clean<=40;
    if(photons) {
      const single=slice<0&&scene[51]===0;
      const slot=Math.max(0,slice),layers=slice<0&&!single?2:1;
      const keep=slice<0?0:clean?1-1/clean:-1/3;
      settleF32[2]=keep; settleF32[3]=single?-1:slot;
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
        enc.copyBufferToTexture({buffer:settleBuf,bytesPerRow:landBpr,rowsPerImage:LZ},{texture:landT},[LX,LZ]);
        enc.copyBufferToTexture({buffer:settleBuf,offset:landBytes,bytesPerRow:glowBpr,rowsPerImage:G[1]},{texture:glowT},G);
      }
    } else ms.photons=0;
    const t=targets;
    flip^=1;
    const needTile=!tilesValid||still<=1||dt>0||fresh>0;
    tracePassDesc.timestampWrites=measure?twDescs[1]:undefined;
    let pass=enc.beginComputePass(tracePassDesc);
    pass.setBindGroup(0,activeGroup0);
    if(needTile) {
      pass.setPipeline(pTile); pass.setBindGroup(1,t.tileG);
      pass.dispatchWorkgroups(Math.ceil(t.tw/8),Math.ceil(t.th/8));
      tilesValid=true;
    }
    pass.setPipeline(!scene[80]&&still===0&&fresh===0&&scene[3]>0.5?pMainFast:pMain);
    pass.setBindGroup(1,t.mainG);
    pass.dispatchWorkgroups(t.tw,t.th);
    pass.end();
    pass=enc.beginRenderPass(t.sprayDesc);
    pass.setPipeline(pSpray); pass.setBindGroup(0,activeGroup0); pass.setBindGroup(1,t.sprayG); pass.drawIndirect(seen,0);
    pass.end();
    const rDesc=t.resolveDesc[flip];
    rDesc.timestampWrites=measure?twDescs[2]:undefined;
    pass=enc.beginRenderPass(rDesc);
    pass.setPipeline(pResolve); pass.setBindGroup(0,activeGroup0); pass.setBindGroup(1,t.resolve[flip]); pass.draw(3); pass.end();
    if(covered&&held>0&&held<99&&offscreen<2&&!measure) {
      dev.queue.submit([enc.finish()]);
      offscreen++;
      dev.queue.onSubmittedWorkDone().then(offscreenDone,offscreenDone);
      return;
    }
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
      enc.resolveQuerySet(query,0,6,stamps,0);
      enc.copyBufferToBuffer(stamps,0,read,0,48);
    }
    dev.queue.submit([enc.finish()]);
    if(measure) {
      const hadPhotons=photons;
      reading=true;
      read.mapAsync(GPUMapMode.READ).then(()=>{
        try {
          const q=new BigInt64Array(read.getMappedRange());
          ms.spray=0;
          for(let i=0;i<3;i++) {
            if(!hadPhotons&&i===0) continue;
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
  return {dev,errors,halfStore,load,has,reset,warm,warmFrame,resize,render,setUltra,redraw(){held=0;if(still>=100) still=98;},scene,get ms(){return ms;},get best(){return best;}};
}
