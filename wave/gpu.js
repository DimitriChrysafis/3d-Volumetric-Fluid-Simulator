import * as code from './shaders.js';

const {UNIFORM,STORAGE,COPY_DST,COPY_SRC}=GPUBufferUsage;
const {TEXTURE_BINDING:T,STORAGE_BINDING:W,RENDER_ATTACHMENT:R,COPY_DST:D}=GPUTextureUsage;

export async function renderer(canvas,meta,sky,shapes) {
  const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'});
  if(!adapter?.features.has('float32-filterable')) throw Error('This demo needs WebGPU with filtered float textures. Use a current browser and a recent GPU.');
  const timing=adapter.features.has('timestamp-query'),half=adapter.features.has('texture-formats-tier1')?'r16float':'r32float';
  const dev=await adapter.requestDevice({
    requiredFeatures:['float32-filterable','texture-formats-tier1','timestamp-query'].filter(f=>adapter.features.has(f)),
    requiredLimits:{maxStorageBufferBindingSize:adapter.limits.maxStorageBufferBindingSize,maxBufferSize:adapter.limits.maxBufferSize},
  });
  const errors=[];
  dev.onuncapturederror=e=>{errors.push(e.error.message);console.error(e.error.message);};
  const ctx=canvas.getContext('webgpu');
  const format=navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({device:dev,format,alphaMode:'opaque'});

  const field=meta.field,blocks=field.map(v=>v/8),fine=field.map(v=>v/2);
  const bricks=blocks[0]*blocks[1]*blocks[2];
  const buffer=(size,usage)=>dev.createBuffer({size,usage});
  const tex=(size,format,usage)=>dev.createTexture({size,format,usage,dimension:size.length>2?'3d':'2d'});
  const linear=dev.createSampler({minFilter:'linear',magFilter:'linear',mipmapFilter:'linear',addressModeU:'clamp-to-edge'});
  const wrap=dev.createSampler({minFilter:'linear',magFilter:'linear',mipmapFilter:'linear',addressModeU:'repeat'});

  const levels=8,skyT=dev.createTexture({size:[sky.width,sky.height],format:'rgba8unorm-srgb',mipLevelCount:levels,usage:T|D|R});
  dev.queue.copyExternalImageToTexture({source:sky},{texture:skyT},[sky.width,sky.height]);
  sky.close();
  {
    const module=dev.createShaderModule({code:code.shrink}),enc=dev.createCommandEncoder();
    const pipeline=dev.createRenderPipeline({layout:'auto',vertex:{module},fragment:{module,targets:[{format:'rgba8unorm-srgb'}]}});
    const view=baseMipLevel=>skyT.createView({baseMipLevel,mipLevelCount:1});
    for(let i=1;i<levels;i++) {
      const pass=enc.beginRenderPass({colorAttachments:[{view:view(i),loadOp:'clear',storeOp:'store'}]});
      pass.setPipeline(pipeline);
      pass.setBindGroup(0,dev.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:view(i-1)}]}));
      pass.draw(3);
      pass.end();
    }
    dev.queue.submit([enc.finish()]);
  }
  const bn=meta.grain;
  const shapeT=tex([bn,bn,shapes.length/bn/bn],'r16float',T|D);
  dev.queue.writeTexture({texture:shapeT},shapes,{bytesPerRow:bn*2,rowsPerImage:bn},[bn,bn,shapes.length/bn/bn]);
  const n3=meta.bend,bodies=meta.bodies.length;

  const slots=[0,1].map(()=>({
    k:-1,
    phi:tex(field,half,T|W),
    flow:tex(blocks,'rgba8snorm',T|D),
    far:tex(blocks,'r8uint',T|D),
  }));
  const tableB=buffer(bricks*4,STORAGE|COPY_DST);
  let dataB=buffer(1<<22,STORAGE|COPY_DST);
  const phi=tex(field,half,T|W),far=tex(blocks,'r32uint',T|W),flow=tex(blocks,'rgba8snorm',T|W);
  const bendT=tex([n3,n3,n3*bodies],'rgba32float',T|D);
  const foamT=tex(fine,half,T|W);
  const cells=buffer(fine[0]*fine[1]*fine[2]*4,STORAGE|COPY_DST);
  const capacity=1<<21;
  const drops=buffer(capacity*32,STORAGE|COPY_DST);
  const seen=buffer(16+capacity*4,STORAGE|COPY_DST|GPUBufferUsage.INDIRECT);
  dev.queue.writeBuffer(seen,0,new Uint32Array([0,1,0,0]));
  const births=buffer(4096*32,STORAGE|COPY_DST);

  const count=1.6e6;
  const dots=buffer(count*16,STORAGE|COPY_DST);

  const [L,H,B]=meta.tank;
  const sun=[.43208,.6811,-.5911],power=[6.314,5.974,5.481],ambient=[2.412,3.112,4.302];
  const shift=[-sun[0]/sun[1]*H,-sun[2]/sun[1]*H],m=.7;
  const x0=Math.min(0,shift[0])-m,x1=L+Math.max(0,shift[0])+m,z0=Math.min(0,shift[1])-m,z1=B+Math.max(0,shift[1])+m;
  const LX=1280,LZ=Math.round(LX*(z1-z0)/(x1-x0)/8)*8,MULT=2;
  const G=meta.tank.map(v=>Math.round(v*Math.cbrt(12960/(L*H*B)))*4);
  const landSize=LX*LZ*4,glowSize=G[0]*G[1]*G[2]*4;
  const land=buffer(landSize*2,STORAGE|COPY_DST),glow=buffer(glowSize*2,STORAGE|COPY_DST);
  const landT=tex([LX,LZ],'r32float',T|W),glowT=tex(G,'r32float',T|W);

  const V=GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT|GPUShaderStage.COMPUTE;
  const g0=dev.createBindGroupLayout({entries:[
    {binding:0,visibility:V,buffer:{type:'uniform'}},
    {binding:1,visibility:V,sampler:{}},
    ...[2,4,5,6].map(binding=>({binding,visibility:V,texture:{viewDimension:'3d'}})),
    {binding:3,visibility:V,texture:{viewDimension:'3d',sampleType:'uint'}},
  ]});
  const scene=new Float32Array(100+24*bodies),sceneB=buffer(scene.byteLength,UNIFORM|COPY_DST);
  const group0=dev.createBindGroup({layout:g0,entries:[
    {binding:0,resource:{buffer:sceneB}},{binding:1,resource:linear},
    {binding:2,resource:phi.createView()},{binding:3,resource:far.createView()},{binding:4,resource:flow.createView()},
    {binding:5,resource:shapeT.createView()},{binding:6,resource:bendT.createView()},
  ]});
  const C=GPUShaderStage.COMPUTE,FV=GPUShaderStage.FRAGMENT|GPUShaderStage.VERTEX;
  const layout=(visibility,entries)=>dev.createBindGroupLayout({entries:entries.map((e,binding)=>({binding,visibility,...e}))});
  const rw={buffer:{type:'storage'}},ro={buffer:{type:'read-only-storage'}},un={buffer:{type:'uniform'}},t2={texture:{}},t2u={texture:{sampleType:'unfilterable-float'}},t3={texture:{viewDimension:'3d'}},sm={sampler:{}};
  const gFoam=layout(C,[un,rw,ro,rw,rw]),gPhoton=layout(C,[rw,rw,un]);
  const gMain=layout(FV,[t2,sm,t3,t2,t3]),gSpray=layout(FV,[ro,ro]),gResolve=layout(FV,[t2,t2u,t2,sm]),gTracer=layout(C,[un,rw,ro]),gPoint=layout(FV,[ro,t2u,ro,ro,t3]);
  const shared=code.shared(meta);
  const module=(...s)=>dev.createShaderModule({code:s.join('\n')});
  const pipe=(l)=>dev.createPipelineLayout({bindGroupLayouts:l});
  const compute=(module,entryPoint,l='auto',constants)=>dev.createComputePipelineAsync({layout:l==='auto'?l:pipe(l),compute:{module,entryPoint,constants}});
  const draw=(module,l,targets,entry='fs',extra={})=>dev.createRenderPipelineAsync({
    layout:l==='auto'?l:pipe(l),vertex:{module,entryPoint:'vs'},fragment:{module,entryPoint:entry,targets},primitive:{topology:'triangle-list'},...extra});
  const mMain=module(shared,code.main),mPoint=module(shared,code.points),mFoam=module(shared,code.foam),mSettle=module(code.settle),mBloom=module(code.bloom);
  const hdr={format:'rgba16float'};
  const [pDecode,pBlend,pSpawn,pAdvance,pGather,pPhoton,pGround,pVolume,pMain,pSpray,pResolve,pDown,pUp,pShow,pDry,pTracer,pPoint,pFly]=await Promise.all([
    compute(module(code.decode(meta,half)),'main'),compute(module(code.blend(half)),'main'),
    compute(mFoam,'spawn',[g0,gFoam]),compute(mFoam,'advance',[g0,gFoam]),compute(module(code.gather(half)),'main'),
    compute(module(shared,code.photons),'main',[g0,gPhoton],{LX,LZ,MULT,GX:G[0],GY:G[1],GZ:G[2]}),
    compute(mSettle,'ground'),compute(mSettle,'volume'),
    draw(mMain,[g0,gMain],[hdr,{format:'r32float'}],'wet',{depthStencil:{format:'depth32float',depthCompare:'always',depthWriteEnabled:true}}),
    draw(module(shared,code.spray),[g0,gSpray],[{...hdr,blend:{color:{srcFactor:'one',dstFactor:'one-minus-src-alpha'},alpha:{srcFactor:'zero',dstFactor:'one'}}},{format:'r32float',writeMask:0}],
      'fs',{depthStencil:{format:'depth32float',depthCompare:'less-equal',depthWriteEnabled:false}}),
    draw(module(shared,code.resolve),[g0,gResolve],[hdr]),
    draw(mBloom,'auto',[hdr],'down'),
    draw(mBloom,'auto',[{...hdr,blend:{color:{srcFactor:'one',dstFactor:'one'},alpha:{srcFactor:'zero',dstFactor:'one'}}}],'up'),
    draw(module(code.show),'auto',[{format}]),
    dev.createRenderPipelineAsync({layout:pipe([g0,gMain]),vertex:{module:mMain,entryPoint:'vs'},fragment:{module:mMain,entryPoint:'fs',targets:[hdr,{format:'r32float'}],constants:{WATER:0}}}),
    compute(module(shared,code.tracers),'main',[g0,gTracer]),
    ...['vs','fly'].map(entryPoint=>dev.createRenderPipelineAsync({layout:pipe([g0,gPoint]),vertex:{module:mPoint,entryPoint},fragment:{module:mPoint,entryPoint:'fs',targets:[hdr]},
      depthStencil:{format:'depth32float',depthCompare:'greater',depthWriteEnabled:true}})),
  ]);
  const group=(layout,...r)=>dev.createBindGroup({layout,entries:r.map((v,binding)=>({binding,resource:v}))});
  const buf=buffer=>({buffer});

  const rank=buffer(2048,STORAGE|COPY_DST);
  {
    const sum=i=>(i&7)+(i>>3&7)+(i>>6);
    const order=Array.from({length:512},(_,i)=>i).sort((a,b)=>sum(a)-sum(b)||a-b);
    const r=new Uint32Array(512);
    order.forEach((v,i)=>r[v]=i);
    dev.queue.writeBuffer(rank,0,r);
  }
  const mixB=buffer(16,UNIFORM|COPY_DST),stepB=buffer(28,UNIFORM|COPY_DST),settleB=buffer(16,UNIFORM|COPY_DST),showB=buffer(16,UNIFORM|COPY_DST);
  const foamG=group(gFoam,buf(stepB),buf(drops),buf(births),buf(cells),buf(seen));
  const wet=buffer(4+bricks*4,STORAGE|COPY_DST),tracerG=group(gTracer,buf(stepB),buf(dots),buf(wet));
  const gatherG=group(pGather.getBindGroupLayout(0),buf(cells),foamT.createView());
  const photonG=group(gPhoton,buf(land),buf(glow),buf(settleB));
  const groundG=dev.createBindGroup({layout:pGround.getBindGroupLayout(0),entries:[{binding:0,resource:buf(land)},{binding:2,resource:landT.createView()},{binding:4,resource:buf(settleB)}]});
  const volumeG=dev.createBindGroup({layout:pVolume.getBindGroupLayout(0),entries:[{binding:1,resource:buf(glow)},{binding:3,resource:glowT.createView()},{binding:4,resource:buf(settleB)}]});
  const sprayG=group(gSpray,buf(drops),buf(seen));
  const mainG=group(gMain,skyT.createView(),wrap,foamT.createView(),landT.createView(),glowT.createView());
  const cellVolume=L*H*B/(G[0]*G[1]*G[2]);
  const photonArea=(x1-x0)*(z1-z0)/(LX*LZ*MULT*MULT)*sun[1];

  let size=[0,0],targets,flip=0,head=0,last,counter=0,still=0,fluid=true,fresh=4,radius=.024,brightness=1;
  function resize(w,h,ow,oh) {
    if(w===size[0]&&h===size[1]&&ow===size[2]&&oh===size[3]) return;
    size=[w,h,ow,oh];
    if(targets) for(const t of [targets.color,targets.depth,targets.near,...targets.history,...targets.glare]) t.destroy();
    const color=tex([w,h],'rgba16float',T|R),depth=tex([w,h],'r32float',T|R),near=tex([w,h],'depth32float',R);
    const history=[0,1].map(()=>tex([ow,oh],'rgba16float',T|R));
    const glare=[];
    for(let i=1;i<=6;i++) glare.push(tex([Math.max(1,ow>>i),Math.max(1,oh>>i)],'rgba16float',T|R));
    const v=glare.map(t=>t.createView()),hv=history.map(t=>t.createView());
    targets={color,depth,near,nv:near.createView(),history,glare,v,hv,cv:color.createView(),dv:depth.createView()};
    targets.points=group(gPoint,buf(dots),targets.dv,buf(drops),buf(seen),glowT.createView());
    targets.resolve=[0,1].map(i=>group(gResolve,targets.cv,targets.dv,hv[1-i],linear));
    targets.down=[...hv,...v.slice(0,-1)].map(s=>group(pDown.getBindGroupLayout(0),s,linear));
    targets.up=v.slice(1).map(s=>group(pUp.getBindGroupLayout(0),s,linear));
    targets.show=[0,1].map(i=>group(pShow.getBindGroupLayout(0),hv[i],linear,v[0],buf(showB)));
    still=0; last=undefined;
  }

  function load(f) {
    const s=slots[f.k&1];
    if(s.k===f.k) return;
    s.k=f.k; s.frame={pad:f.pad,pose:f.pose,bend:f.bend};
    if(f.coeff.byteLength>dataB.size) {
      dataB.destroy();
      dataB=buffer(Math.ceil(f.coeff.byteLength*1.3/4)*4,STORAGE|COPY_DST);
      for(const slot of slots) slot.group=undefined;
    }
    s.group??=group(pDecode.getBindGroupLayout(0),buf(wet),buf(tableB),buf(dataB),buf(rank),s.phi.createView());
    dev.queue.writeBuffer(tableB,0,f.table);
    dev.queue.writeBuffer(wet,0,f.wet);
    dev.queue.writeBuffer(dataB,0,f.coeff);
    dev.queue.writeTexture({texture:s.flow},f.flow,{bytesPerRow:blocks[0]*4,rowsPerImage:blocks[1]},blocks);
    dev.queue.writeTexture({texture:s.far},f.far,{bytesPerRow:blocks[0],rowsPerImage:blocks[1]},blocks);
    const enc=dev.createCommandEncoder(),pass=enc.beginComputePass();
    pass.setPipeline(pDecode);
    pass.setBindGroup(0,s.group);
    pass.dispatchWorkgroups(...blocks);
    pass.end();
    dev.queue.submit([enc.finish()]);
  }
  const has=k=>slots[k&1].k===k;
  const blends=new Map();
  const bend=new Float32Array(n3**3*bodies*4);
  const g=meta.gravity??0;
  function pose(a,b,f,time) {
    scene[72]=a.pad+(b.pad-a.pad)*f;
    meta.gates.forEach((g,n)=>{
      const v=Math.min(1,Math.max(0,(time-g.start)/g.time));
      scene.set([g.from,g.to,g.top*(1-v*v*v*(10-15*v+6*v*v))],88+n*4);
    });
    scene[71]=0;
    meta.bodies.forEach((body,n)=>{
      const at=100+n*24,p=new Float64Array(15);
      for(let i=0;i<15;i++) p[i]=a.pose[n*15+i]+(b.pose[n*15+i]-a.pose[n*15+i])*f;
      const [a0,a1,a2,b0,b1,b2,c0,c1,c2]=p;
      const det=a0*(b1*c2-b2*c1)-b0*(a1*c2-a2*c1)+c0*(a1*b2-a2*b1);
      const early=Math.max(Math.min(0,time-body.start),g?body.v[1]/g:-1e3);
      const c=[0,1,2].map(i=>p[9+i]+body.v[i]*early);
      c[1]-=g*early*early/2;
      scene.set([(b1*c2-c1*b2)/det,(c0*b2-b0*c2)/det,(b0*c1-c0*b1)/det,0],at);
      scene.set([(c1*a2-a1*c2)/det,(a0*c2-c0*a2)/det,(c0*a1-a0*c1)/det,0],at+4);
      scene.set([(a1*b2-b1*a2)/det,(b0*a2-a0*b2)/det,(a0*b1-b0*a1)/det,0],at+8);
      const reach=!g&&early<-1.6?0:body.size*meta.reach[body.shape];
      if(reach&&c[1]+reach>H) scene[71]=1;
      scene.set([...c,body.size,p[12],p[13],p[14],reach],at+12);
      scene.set([...body.color,body.shape],at+20);
    });
    for(let i=0;i<bend.length;i++) bend[i]=a.bend[i]+(b.bend[i]-a.bend[i])*f;
    dev.queue.writeTexture({texture:bendT},bend,{bytesPerRow:n3*16,rowsPerImage:n3},[n3,n3,n3*bodies]);
  }
  function advance(enc,k,f,dt,spawn) {
    const a=slots[k&1],b=has(k+1)?slots[(k+1)&1]:a;
    const id=(k&1)*2+(b===a?1:0);
    if(!blends.has(id)) blends.set(id,group(pBlend.getBindGroupLayout(0),buf(mixB),linear,a.phi.createView(),b.phi.createView(),a.flow.createView(),b.flow.createView(),
      a.far.createView(),b.far.createView(),phi.createView(),far.createView(),flow.createView()));
    dev.queue.writeBuffer(mixB,0,new Float32Array([b===a?0:f,1/meta.fps,meta.voxel,0]));
    pose(a.frame,b.frame,b===a?0:f,(k+f)/meta.fps);
    const n=spawn?spawn.births:0;
    const copies=n?Math.max(1,Math.min(8,Math.round(3*spawn.total/n))):1;
    const step=new Uint32Array([0,n,copies,head,capacity,counter*7919+k,dt||fresh?count:0]);
    new Float32Array(step.buffer)[0]=dt;
    dev.queue.writeBuffer(stepB,0,step);
    if(n) dev.queue.writeBuffer(births,0,spawn.born);
    let pass=enc.beginComputePass();
    pass.setPipeline(pBlend);
    pass.setBindGroup(0,blends.get(id));
    pass.dispatchWorkgroups(...blocks);
    pass.end();
    if(dt>0||n||resetDrops) {
      resetDrops=false;
      enc.clearBuffer(cells);
      enc.clearBuffer(seen,0,4);
      pass=enc.beginComputePass();
      pass.setBindGroup(0,group0);
      pass.setBindGroup(1,foamG);
      if(n) {
        pass.setPipeline(pSpawn);
        pass.dispatchWorkgroups(64,Math.ceil(n*copies/4096));
        head=(head+n*copies)%capacity;
      }
      pass.setPipeline(pAdvance);
      pass.dispatchWorkgroups(256,Math.ceil(capacity/65536));
      pass.setPipeline(pGather);
      pass.setBindGroup(0,gatherG);
      pass.dispatchWorkgroups(...fine.map(v=>Math.ceil(v/4)));
      pass.end();
    }
    if(!fluid&&(dt>0||fresh)) {
      pass=enc.beginComputePass();
      pass.setPipeline(pTracer);
      pass.setBindGroup(0,group0);
      pass.setBindGroup(1,tracerG);
      pass.dispatchWorkgroups(256,Math.ceil(count/65536));
      pass.end();
    }
    fresh=Math.max(0,fresh-1);
  }
  let resetDrops=false,slice=-1,water,clean=0;
  function reset() {
    const enc=dev.createCommandEncoder();
    enc.clearBuffer(drops);
    enc.clearBuffer(dots);
    resetDrops=true;
    slice=-1;
    enc.clearBuffer(seen,0,4);
    dev.queue.submit([enc.finish()]);
    head=0;
    still=0;
    fresh=4;
    last=undefined;
  }
  scene.set([L,H,B,meta.lo,...field,meta.voxel,...sun,0,...power,0,...ambient,0],52);
  scene.set([0,meta.ramp[0],meta.ramp[1],meta.half,x0,z0,x1-x0,z1-z0],72);
  function warm(k,dt,spawn) {
    scene.set([0,++counter,0,meta.dx],80);
    const enc=dev.createCommandEncoder();
    advance(enc,k,0,dt,spawn);
    dev.queue.writeBuffer(sceneB,0,scene);
    dev.queue.submit([enc.finish()]);
  }
  const query=timing&&dev.createQuerySet({type:'timestamp',count:8}),stamps=timing&&buffer(64,GPUBufferUsage.QUERY_RESOLVE|COPY_SRC),read=timing&&buffer(64,GPUBufferUsage.MAP_READ|COPY_DST);
  let reading=false,ms={},best={};
  const names=['photons','trace','spray','resolve'];
  const halton=(i,b)=>{let f=1,r=0;for(;i;i=Math.floor(i/b)) {f/=b;r+=f*(i%b);}return r;};
  function render({k,f,dt,spawn,view,fade,frozen,shutter,measure}) {
    counter++;
    still=frozen?still+1:0;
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
    scene.set([fluid?0:.75,1/(2*meta.voxel)**3,still>1?1:0,96],84);
    dev.queue.writeBuffer(showB,0,new Float32Array([canvas.width,canvas.height,.44*brightness,fade]));
    const enc=dev.createCommandEncoder();
    measure=measure&&query&&!reading;
    const mark=i=>measure?{timestampWrites:{querySet:query,beginningOfPassWriteIndex:i*2,endOfPassWriteIndex:i*2+1}}:{};
    if(dt||fresh||!scene[3]) advance(enc,k,f,dt,spawn);
    dev.queue.writeBuffer(sceneB,0,scene);
    clean=slice>=0&&water===k+f?clean+1:0;
    water=k+f;
    const photons=clean<=20;
    if(photons) {
      const slot=Math.max(0,slice),layers=slice<0?2:1;
      const keep=slice<0?0:clean?1-1/clean:1/3;
      dev.queue.writeBuffer(settleB,0,new Float32Array([1/1024/(MULT*MULT),photonArea/8192/cellVolume/sun[1],keep,slot]));
      enc.clearBuffer(land,slot*landSize,layers*landSize);
      enc.clearBuffer(glow,slot*glowSize,layers*glowSize);
      const pass=enc.beginComputePass(mark(0));
      pass.setPipeline(pPhoton);
      pass.setBindGroup(0,group0); pass.setBindGroup(1,photonG);
      pass.dispatchWorkgroups(LX*MULT/16,LZ*MULT/8,layers);
      slice=1-slot;
      pass.setPipeline(pGround); pass.setBindGroup(0,groundG);
      pass.dispatchWorkgroups(LX/8,LZ/8);
      pass.setPipeline(pVolume); pass.setBindGroup(0,volumeG);
      pass.dispatchWorkgroups(...G.map(v=>v/4));
      pass.end();
    } else ms.photons=0;
    const t=targets;
    flip^=1;
    const near={view:t.nv,depthClearValue:0,depthLoadOp:'clear',depthStoreOp:'discard'};
    const full=(views,i,load='clear',depthStencilAttachment)=>enc.beginRenderPass({colorAttachments:views.map(view=>({view,loadOp:load,storeOp:'store'})),depthStencilAttachment,...(i===undefined?{}:mark(i))});
    let pass=full([t.cv,t.dv],1,'clear',fluid?near:undefined);
    pass.setPipeline(fluid?pMain:pDry); pass.setBindGroup(0,group0); pass.setBindGroup(1,mainG); pass.draw(3);
    if(fluid) {
      pass.setPipeline(pSpray); pass.setBindGroup(1,sprayG); pass.drawIndirect(seen,0);
    }
    pass.end();
    if(!fluid) {
      pass=full([t.cv],2,'load',near);
      pass.setBindGroup(0,group0); pass.setBindGroup(1,t.points);
      pass.setPipeline(pPoint); pass.draw(3*count);
      pass.setPipeline(pFly); pass.drawIndirect(seen,0); pass.end();
    }
    pass=full([t.hv[flip]],3);
    pass.setPipeline(pResolve); pass.setBindGroup(0,group0); pass.setBindGroup(1,t.resolve[flip]); pass.draw(3); pass.end();
    t.v.forEach((v,i)=>{
      pass=full([v]);
      pass.setPipeline(pDown); pass.setBindGroup(0,t.down[i?i+1:flip]); pass.draw(3); pass.end();
    });
    for(let i=t.v.length-2;i>=0;i--) {
      pass=full([t.v[i]],undefined,'load');
      pass.setPipeline(pUp); pass.setBindGroup(0,t.up[i]); pass.draw(3); pass.end();
    }
    pass=full([ctx.getCurrentTexture().createView()]);
    pass.setPipeline(pShow); pass.setBindGroup(0,t.show[flip]); pass.draw(3); pass.end();
    measure=measure&&photons;
    if(measure) {
      enc.resolveQuerySet(query,0,8,stamps,0);
      enc.copyBufferToBuffer(stamps,0,read,0,64);
    }
    dev.queue.submit([enc.finish()]);
    if(measure) {
      const merged=fluid;
      reading=true;
      read.mapAsync(GPUMapMode.READ).then(()=>{
        const q=new BigInt64Array(read.getMappedRange());
        for(let i=0;i<4;i++) {
          if(merged&&i===2) {ms.spray=0;continue;}
          const v=Number(q[i*2+1]-q[i*2])/1e6,n=names[i];
          if(v>0) {ms[n]=v;best[n]=Math.min(best[n]??1e9,v);}
        }
        read.unmap(); reading=false;
      },()=>{});
    }
  }
  function look(v) {
    if('fluid' in v&&v.fluid!==fluid) {fluid=v.fluid;fresh=4;}
    radius=v.radius??radius;
    brightness=v.brightness??brightness;
    still=0;
  }
  return {dev,count,look,errors,load,has,reset,warm,resize,render,scene,get ms(){return ms;},get best(){return best;}};
}
