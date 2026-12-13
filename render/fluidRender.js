// High-performance Dual-Mode Renderer (Particles Mode + Photorealistic SSFR Fluid Mode):
// 1. Hi-Z occlusion culling appended into the simulator's single mega compute pass (zero extra pass boundary!)
// 2. Cached raymarched static scene pre-pass (runs ONLY when camera, slope, or wood planks change!)
// 3. Particles Mode: Single TBDR-friendly render pass (1-tap Scene Blit -> Rubber Ducks -> Speed-Colored Spheres)
// 4. Fluid Mode: Offscreen BG (Scene + Ducks) -> Surface Depth+Speed Splat -> Half-Res Thickness ->
//                4-Pass Adaptive Narrow-Range Depth/Speed Filter -> PBR Water Composite (Refraction, Caustics, Beer-Lambert, Fresnel, Foam)

export class FluidRenderer {
    constructor(
        device, canvas, presentationFormat,
        radius, fov, posBufs,
        renderUniformBuffer, blockBuffer, duckBuffer
    ) {
        this.device = device;
        this.canvas = canvas;
        this.presentationFormat = presentationFormat;
        this.posBufs = posBufs;
        this.renderUniformBuffer = renderUniformBuffer;
        this.blockBuffer = blockBuffer;
        this.duckBuffer = duckBuffer;
        this.clearColor = { r: 0.89, g: 0.92, b: 0.95, a: 1.0 };
        this.lastParticleCount = -1;
        this.cullParamsData = new Uint32Array(4);
        this.sceneCacheValid = false;
        this.cullValid = false;
        this.renderMode = 'particles';
        this.fluidTargetsAllocated = false;
    }

    async initialize() {
        const v = '20261212zh';
        const [sceneSdf, sceneWgsl, duckWgsl, sphere, spherePrepare, ssfrWgsl] = await Promise.all([
            fetch(`mls-mpm/sceneSdf.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/scene.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/duck.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/sphere.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/spherePrepare.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/ssfr.wgsl?v=${v}`).then(r => r.text()),
        ]);

        const sceneModule = this.device.createShaderModule({ label: 'scene', code: sceneSdf + '\n' + sceneWgsl });
        const duckModule = this.device.createShaderModule({ label: 'duck', code: duckWgsl });
        const sphereModule = this.device.createShaderModule({ label: 'sphere', code: sphere });
        const prepareModule = this.device.createShaderModule({ label: 'spherePrepare', code: spherePrepare });
        const ssfrModule = this.device.createShaderModule({ label: 'ssfr', code: ssfrWgsl });

        // --- Hi-Z occlusion culling buffers ---
        this.coverBuffer = this.device.createBuffer({
            label: 'occlusion cover buffer',
            size: 1024 * 1024 * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.coarseBuffer = this.device.createBuffer({
            label: 'coarse occlusion buffer',
            size: 256 * 256 * 4,
            usage: GPUBufferUsage.STORAGE,
        });
        // posBufs[0] is 16B/particle; VisibleInstance is also 16B/particle!
        this.visibleBuffer = this.device.createBuffer({
            label: 'visible instances buffer',
            size: this.posBufs[0].size,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX,
        });
        this.drawArgsBuffer = this.device.createBuffer({
            label: 'sphere drawIndirect buffer',
            size: 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.drawArgsBuffer, 0, new Uint32Array([4, 0, 0, 0]));
        this.cullParamsBuffer = this.device.createBuffer({
            label: 'cull params buffer',
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        this.markPipeline = this.device.createComputePipeline({
            label: 'sphere mark pipeline',
            layout: 'auto',
            compute: { module: sphereModule, entryPoint: 'mark' },
        });
        this.buildCoarsePipeline = this.device.createComputePipeline({
            label: 'sphere build_coarse pipeline',
            layout: 'auto',
            compute: { module: prepareModule, entryPoint: 'build_coarse' },
        });
        this.preparePipeline = this.device.createComputePipeline({
            label: 'sphere prepare pipeline',
            layout: 'auto',
            compute: { module: prepareModule, entryPoint: 'prepare' },
        });

        this.markBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.markPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.renderUniformBuffer } },
                { binding: 2, resource: { buffer: this.cullParamsBuffer } },
                { binding: 3, resource: { buffer: this.coverBuffer } },
            ],
        }));
        this.buildCoarseBindGroup = this.device.createBindGroup({
            layout: this.buildCoarsePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 3, resource: { buffer: this.coverBuffer } },
                { binding: 6, resource: { buffer: this.coarseBuffer } },
            ],
        });
        this.prepareBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.preparePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.renderUniformBuffer } },
                { binding: 2, resource: { buffer: this.cullParamsBuffer } },
                { binding: 3, resource: { buffer: this.coverBuffer } },
                { binding: 4, resource: { buffer: this.visibleBuffer } },
                { binding: 5, resource: { buffer: this.drawArgsBuffer } },
                { binding: 6, resource: { buffer: this.coarseBuffer } },
            ],
        }));

        // --- Shared Scene / Particles Render Pipelines ---
        const sceneLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
            ],
        });
        const blitLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
            ],
        });
        const duckLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
            ],
        });
        const sphereLayout = this.device.createBindGroupLayout({
            entries: [{ binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }],
        });

        this.scenePipeline = this.device.createRenderPipeline({
            label: 'cached deck + wood planks pipeline',
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [sceneLayout] }),
            vertex: { module: sceneModule, entryPoint: 'vs' },
            fragment: {
                module: sceneModule,
                entryPoint: 'fs_opaque',
                targets: [{ format: this.presentationFormat }],
            },
            primitive: { topology: 'triangle-list' },
            depthStencil: { depthWriteEnabled: true, depthCompare: 'always', format: 'depth32float' },
        });

        this.blitPipeline = this.device.createRenderPipeline({
            label: 'static scene color+depth blit pipeline',
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [blitLayout] }),
            vertex: { module: sceneModule, entryPoint: 'vs' },
            fragment: {
                module: sceneModule,
                entryPoint: 'fs_blit',
                targets: [{ format: this.presentationFormat }],
            },
            primitive: { topology: 'triangle-list' },
            depthStencil: { depthWriteEnabled: true, depthCompare: 'always', format: 'depth32float' },
        });

        this.duckPipeline = this.device.createRenderPipeline({
            label: 'local-space rubber ducks pipeline',
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [duckLayout] }),
            vertex: { module: duckModule, entryPoint: 'vs' },
            fragment: {
                module: duckModule,
                entryPoint: 'fs',
                targets: [{ format: this.presentationFormat }],
            },
            primitive: { topology: 'triangle-list', cullMode: 'front' },
            depthStencil: { depthWriteEnabled: true, depthCompare: 'less', format: 'depth32float' },
        });

        this.spherePipeline = this.device.createRenderPipeline({
            label: 'sphere pipeline',
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [sphereLayout] }),
            vertex: {
                module: sphereModule,
                entryPoint: 'vs',
                buffers: [{
                    arrayStride: 16,
                    stepMode: 'instance',
                    attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x3' },
                        { shaderLocation: 1, offset: 12, format: 'unorm8x4' },
                    ],
                }],
            },
            fragment: {
                module: sphereModule,
                entryPoint: 'fs',
                targets: [{ format: this.presentationFormat }],
            },
            primitive: { topology: 'triangle-strip' },
            depthStencil: { depthWriteEnabled: true, depthCompare: 'less', format: 'depth32float' },
        });

        // --- Photorealistic SSFR Fluid Mode Pipelines ---
        this.linearSampler = this.device.createSampler({
            magFilter: 'linear',
            minFilter: 'linear',
            addressModeU: 'clamp-to-edge',
            addressModeV: 'clamp-to-edge',
        });

        this.ssfrSplatLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
            ],
        });
        this.ssfrSmoothLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
            ],
        });
        this.ssfrCompositeLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
                { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
                { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
                { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
            ],
        });

        this.fluidDepthPipeline = this.device.createRenderPipeline({
            label: 'ssfr fluid surface depth+speed pipeline',
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.ssfrSplatLayout] }),
            vertex: {
                module: ssfrModule,
                entryPoint: 'vs_depth',
                buffers: [{
                    arrayStride: 16,
                    stepMode: 'instance',
                    attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x3' },
                        { shaderLocation: 1, offset: 12, format: 'unorm8x4' },
                    ],
                }],
            },
            fragment: {
                module: ssfrModule,
                entryPoint: 'fs_depth',
                targets: [{ format: 'rg32float' }],
            },
            primitive: { topology: 'triangle-strip' },
            depthStencil: { depthWriteEnabled: true, depthCompare: 'less', format: 'depth32float' },
        });

        this.fluidThickPipeline = this.device.createRenderPipeline({
            label: 'ssfr half-res thickness pipeline',
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.ssfrSplatLayout] }),
            vertex: {
                module: ssfrModule,
                entryPoint: 'vs_thick',
                buffers: [{
                    arrayStride: 16,
                    stepMode: 'instance',
                    attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x3' },
                    ],
                }],
            },
            fragment: {
                module: ssfrModule,
                entryPoint: 'fs_thick',
                targets: [{
                    format: 'r16float',
                    blend: {
                        color: { operation: 'add', srcFactor: 'one', dstFactor: 'one' },
                        alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one' },
                    },
                }],
            },
            primitive: { topology: 'triangle-strip' },
        });

        const smoothPipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.ssfrSmoothLayout] });
        const makeSmoothPipeline = (entryPoint) => this.device.createRenderPipeline({
            label: `ssfr ${entryPoint} pipeline`,
            layout: smoothPipelineLayout,
            vertex: { module: ssfrModule, entryPoint: 'vs_fullscreen' },
            fragment: {
                module: ssfrModule,
                entryPoint,
                targets: [{ format: 'rg32float' }],
            },
            primitive: { topology: 'triangle-list' },
        });
        this.fluidSmoothH2 = makeSmoothPipeline('fs_smooth_h2');
        this.fluidSmoothV2 = makeSmoothPipeline('fs_smooth_v2');
        this.fluidSmoothH1 = makeSmoothPipeline('fs_smooth_h1');
        this.fluidSmoothV1 = makeSmoothPipeline('fs_smooth_v1');

        this.fluidCompositePipeline = this.device.createRenderPipeline({
            label: 'ssfr photorealistic water composite pipeline',
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.ssfrCompositeLayout] }),
            vertex: { module: ssfrModule, entryPoint: 'vs_fullscreen' },
            fragment: {
                module: ssfrModule,
                entryPoint: 'fs_composite',
                targets: [{ format: this.presentationFormat }],
            },
            primitive: { topology: 'triangle-list' },
        });

        this.sceneBindGroup = this.device.createBindGroup({
            layout: sceneLayout,
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.blockBuffer } },
            ],
        });
        this.blitLayout = blitLayout;
        this.duckLayout = duckLayout;
        this.duckBindGroup = this.device.createBindGroup({
            layout: duckLayout,
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.duckBuffer } },
            ],
        });
        this.sphereBindGroup = this.device.createBindGroup({
            layout: sphereLayout,
            entries: [{ binding: 1, resource: { buffer: this.renderUniformBuffer } }],
        });

        // Hoisted reusable pass descriptors (zero per-frame JS allocations)
        this._cachePassDesc = {
            colorAttachments: [{ view: null, clearValue: this.clearColor, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: null, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        };
        this._mainPassDesc = {
            colorAttachments: [{ view: null, clearValue: this.clearColor, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: null, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
        };
        this._bgPassDesc = {
            colorAttachments: [{ view: null, clearValue: this.clearColor, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: null, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        };
        this._fluidDepthPassDesc = {
            colorAttachments: [{ view: null, clearValue: { r: 1e5, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: null, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
        };
        this._fluidThickPassDesc = {
            colorAttachments: [{ view: null, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
        };
        this._smoothToBPassDesc = {
            colorAttachments: [{ view: null, clearValue: { r: 1e5, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
        };
        this._smoothToAPassDesc = {
            colorAttachments: [{ view: null, clearValue: { r: 1e5, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
        };
        this._compositePassDesc = {
            colorAttachments: [{ view: null, clearValue: this.clearColor, loadOp: 'clear', storeOp: 'store' }],
        };

        this.allocateTargets(this.canvas.width, this.canvas.height);
    }

    setRenderMode(mode) {
        const next = mode === 'fluid' ? 'fluid' : 'particles';
        if (next === this.renderMode) return;
        this.renderMode = next;
        if (next === 'fluid' && !this.fluidTargetsAllocated && this.texW > 0 && this.texH > 0) {
            this.allocateFluidTargets(this.texW, this.texH);
        }
    }

    setDuckBuffer(newDuckBuffer) {
        this.duckBuffer = newDuckBuffer;
        this.duckBindGroup = this.device.createBindGroup({
            layout: this.duckLayout,
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.duckBuffer } },
            ],
        });
    }

    invalidateSceneCache() {
        this.sceneCacheValid = false;
    }

    invalidateCull() {
        this.cullValid = false;
    }

    destroyFluidTargets() {
        if (!this.fluidTargetsAllocated) return;
        this.bgColorTex.destroy();
        this.fluidZTex.destroy();
        this.fluidDepthA.destroy();
        this.fluidDepthB.destroy();
        this.thickTex.destroy();
        this.fluidTargetsAllocated = false;
    }

    allocateFluidTargets(w, h) {
        this.destroyFluidTargets();
        const hw = Math.max(1, w >> 1);
        const hh = Math.max(1, h >> 1);

        this.bgColorTex = this.device.createTexture({
            label: 'ssfr offscreen bg color',
            size: [w, h, 1],
            format: this.presentationFormat,
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.fluidZTex = this.device.createTexture({
            label: 'ssfr fluid hardware depth',
            size: [w, h, 1],
            format: 'depth32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.fluidDepthA = this.device.createTexture({
            label: 'ssfr fluid linear depth+speed A',
            size: [w, h, 1],
            format: 'rg32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.fluidDepthB = this.device.createTexture({
            label: 'ssfr fluid linear depth+speed B',
            size: [w, h, 1],
            format: 'rg32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.thickTex = this.device.createTexture({
            label: 'ssfr half-res thickness',
            size: [hw, hh, 1],
            format: 'r16float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });

        this.bgColorView = this.bgColorTex.createView();
        this.fluidZView = this.fluidZTex.createView();
        this.fluidDepthAView = this.fluidDepthA.createView();
        this.fluidDepthBView = this.fluidDepthB.createView();
        this.thickView = this.thickTex.createView();

        this.ssfrSplatBindGroup = this.device.createBindGroup({
            layout: this.ssfrSplatLayout,
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: this.depthView },
            ],
        });
        this.ssfrSmoothAtoB = this.device.createBindGroup({
            layout: this.ssfrSmoothLayout,
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: this.fluidDepthAView },
            ],
        });
        this.ssfrSmoothBtoA = this.device.createBindGroup({
            layout: this.ssfrSmoothLayout,
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: this.fluidDepthBView },
            ],
        });
        this.ssfrCompositeBindGroup = this.device.createBindGroup({
            layout: this.ssfrCompositeLayout,
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: this.fluidDepthAView },
                { binding: 2, resource: this.bgColorView },
                { binding: 3, resource: this.depthView },
                { binding: 4, resource: this.thickView },
                { binding: 5, resource: this.linearSampler },
            ],
        });

        this._bgPassDesc.colorAttachments[0].view = this.bgColorView;
        this._bgPassDesc.depthStencilAttachment.view = this.depthView;
        this._fluidDepthPassDesc.colorAttachments[0].view = this.fluidDepthAView;
        this._fluidDepthPassDesc.depthStencilAttachment.view = this.fluidZView;
        this._fluidThickPassDesc.colorAttachments[0].view = this.thickView;
        this._smoothToBPassDesc.colorAttachments[0].view = this.fluidDepthBView;
        this._smoothToAPassDesc.colorAttachments[0].view = this.fluidDepthAView;
        this.fluidTargetsAllocated = true;
    }

    allocateTargets(w, h) {
        if (this.depthTex) {
            this.depthTex.destroy();
            this.cachedColorTex.destroy();
            this.cachedDepthTex.destroy();
        }
        this.texW = w;
        this.texH = h;
        this.sceneCacheValid = false;
        this.cullValid = false;

        this.depthTex = this.device.createTexture({
            label: 'main/bg depth buffer',
            size: [w, h, 1],
            format: 'depth32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.cachedColorTex = this.device.createTexture({
            label: 'cached scene color',
            size: [w, h, 1],
            format: this.presentationFormat,
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.cachedDepthTex = this.device.createTexture({
            label: 'cached scene depth',
            size: [w, h, 1],
            format: 'depth32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });

        this.depthView = this.depthTex.createView();
        this.cachedColorView = this.cachedColorTex.createView();
        this.cachedDepthView = this.cachedDepthTex.createView();

        this.blitBindGroup = this.device.createBindGroup({
            layout: this.blitLayout,
            entries: [
                { binding: 0, resource: this.cachedColorView },
                { binding: 1, resource: this.cachedDepthView },
            ],
        });

        this._cachePassDesc.colorAttachments[0].view = this.cachedColorView;
        this._cachePassDesc.depthStencilAttachment.view = this.cachedDepthView;
        this._mainPassDesc.depthStencilAttachment.view = this.depthView;

        if (this.fluidTargetsAllocated || this.renderMode === 'fluid') {
            this.allocateFluidTargets(w, h);
        }
    }

    // Hoisted into the simulator's single pre-pass blit batch!
    prepareCull(commandEncoder, numParticles) {
        if (numParticles !== this.lastParticleCount) {
            this.cullParamsData[0] = numParticles;
            this.device.queue.writeBuffer(this.cullParamsBuffer, 0, this.cullParamsData);
            this.lastParticleCount = numParticles;
        }
        if (numParticles > 0) {
            commandEncoder.clearBuffer(this.coverBuffer);
            commandEncoder.clearBuffer(this.drawArgsBuffer, 4, 4);
        }
    }

    // Appended directly into the simulator's single mega compute pass!
    appendCull(computePass, numParticles, posIdx = 0) {
        if (numParticles <= 0) return;
        const markGroups = Math.ceil(numParticles / 128);
        const prepareGroups = Math.ceil(numParticles / 64);
        computePass.setPipeline(this.markPipeline);
        computePass.setBindGroup(0, this.markBindGroups[posIdx]);
        computePass.dispatchWorkgroups(markGroups);
        computePass.setPipeline(this.buildCoarsePipeline);
        computePass.setBindGroup(0, this.buildCoarseBindGroup);
        computePass.dispatchWorkgroups(256);
        computePass.setPipeline(this.preparePipeline);
        computePass.setBindGroup(0, this.prepareBindGroups[posIdx]);
        computePass.dispatchWorkgroups(prepareGroups);
        this.cullValid = true;
    }

    // Standalone cull pass used only when paused and camera/canvas changed
    executeCullStandalone(commandEncoder, numParticles, posIdx = 0) {
        if (numParticles <= 0) return;
        this.prepareCull(commandEncoder, numParticles);
        const pass = commandEncoder.beginComputePass();
        this.appendCull(pass, numParticles, posIdx);
        pass.end();
    }

    executeRender(context, commandEncoder, numParticles, duckCount = 0, sceneDirty = true) {
        if (this.canvas.width !== this.texW || this.canvas.height !== this.texH) {
            this.allocateTargets(this.canvas.width, this.canvas.height);
        }

        // Update cached static scene ONLY when camera, slope, or wood planks visually changed!
        if (!this.sceneCacheValid || sceneDirty) {
            const cPass = commandEncoder.beginRenderPass(this._cachePassDesc);
            cPass.setPipeline(this.scenePipeline);
            cPass.setBindGroup(0, this.sceneBindGroup);
            cPass.draw(3);
            cPass.end();
            this.sceneCacheValid = true;
        }

        const swapView = context.getCurrentTexture().createView();

        // --- Photorealistic Fluid Render Mode (SSFR) ---
        if (this.renderMode === 'fluid' && numParticles > 0) {
            if (!this.fluidTargetsAllocated) {
                this.allocateFluidTargets(this.texW, this.texH);
            }

            // 1. Opaque Background Pass: cached deck+planks+sky + floating rubber ducks
            const bgPass = commandEncoder.beginRenderPass(this._bgPassDesc);
            bgPass.setPipeline(this.blitPipeline);
            bgPass.setBindGroup(0, this.blitBindGroup);
            bgPass.draw(3);
            if (duckCount > 0) {
                bgPass.setPipeline(this.duckPipeline);
                bgPass.setBindGroup(0, this.duckBindGroup);
                bgPass.draw(36, duckCount);
            }
            bgPass.end();

            // 2. Fluid Surface Depth + Speed Splat (clipped against BG deck, planks, and ducks)
            const depthPass = commandEncoder.beginRenderPass(this._fluidDepthPassDesc);
            depthPass.setPipeline(this.fluidDepthPipeline);
            depthPass.setBindGroup(0, this.ssfrSplatBindGroup);
            depthPass.setVertexBuffer(0, this.visibleBuffer);
            depthPass.drawIndirect(this.drawArgsBuffer, 0);
            depthPass.end();

            // 3. Half-Res Additive Thickness Splat (preserves crystal-clear spray & waterfall droplets)
            const thickPass = commandEncoder.beginRenderPass(this._fluidThickPassDesc);
            thickPass.setPipeline(this.fluidThickPipeline);
            thickPass.setBindGroup(0, this.ssfrSplatBindGroup);
            thickPass.setVertexBuffer(0, this.visibleBuffer);
            thickPass.drawIndirect(this.drawArgsBuffer, 0);
            thickPass.end();

            // 4. 4-Pass Adaptive Separable Narrow-Range Filter (H2 -> V2 -> H1 -> V1)
            let sPass = commandEncoder.beginRenderPass(this._smoothToBPassDesc);
            sPass.setPipeline(this.fluidSmoothH2);
            sPass.setBindGroup(0, this.ssfrSmoothAtoB);
            sPass.draw(3);
            sPass.end();

            sPass = commandEncoder.beginRenderPass(this._smoothToAPassDesc);
            sPass.setPipeline(this.fluidSmoothV2);
            sPass.setBindGroup(0, this.ssfrSmoothBtoA);
            sPass.draw(3);
            sPass.end();

            sPass = commandEncoder.beginRenderPass(this._smoothToBPassDesc);
            sPass.setPipeline(this.fluidSmoothH1);
            sPass.setBindGroup(0, this.ssfrSmoothAtoB);
            sPass.draw(3);
            sPass.end();

            sPass = commandEncoder.beginRenderPass(this._smoothToAPassDesc);
            sPass.setPipeline(this.fluidSmoothV1);
            sPass.setBindGroup(0, this.ssfrSmoothBtoA);
            sPass.draw(3);
            sPass.end();

            // 5. Final Photorealistic Water Composite directly into Swapchain
            this._compositePassDesc.colorAttachments[0].view = swapView;
            const compPass = commandEncoder.beginRenderPass(this._compositePassDesc);
            compPass.setPipeline(this.fluidCompositePipeline);
            compPass.setBindGroup(0, this.ssfrCompositeBindGroup);
            compPass.draw(3);
            compPass.end();
            return;
        }

        // --- Fast Single-Pass Particles Render Mode ---
        this._mainPassDesc.colorAttachments[0].view = swapView;
        const pass = commandEncoder.beginRenderPass(this._mainPassDesc);

        pass.setPipeline(this.blitPipeline);
        pass.setBindGroup(0, this.blitBindGroup);
        pass.draw(3);

        if (duckCount > 0) {
            pass.setPipeline(this.duckPipeline);
            pass.setBindGroup(0, this.duckBindGroup);
            pass.draw(36, duckCount);
        }

        if (numParticles > 0) {
            pass.setPipeline(this.spherePipeline);
            pass.setBindGroup(0, this.sphereBindGroup);
            pass.setVertexBuffer(0, this.visibleBuffer);
            pass.drawIndirect(this.drawArgsBuffer, 0);
        }

        pass.end();
    }
}
