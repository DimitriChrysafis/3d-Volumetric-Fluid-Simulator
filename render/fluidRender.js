// High-performance Dual-Mode Renderer (Particles Mode + Photorealistic SSFR Fluid Mode):
// 1. Dynamic W x H pixel-center exact 6-level Hi-Z pyramid buffer (padW x padH: cover -> coarse -> super -> mega + coarse_fmin + fmin2)
//    seeded from static cachedDepthTex, push-down/pull-up build, exact row-slab B6 bin cull -> indirect sub-chunk prepare
//    with fmin2 fast reject and per-splat open-pixel quad rects, live cell_mass submergence probe
// 2. Cached raymarched static scene pre-pass (runs ONLY when camera, slope, or wood planks change!)
// 3. Particles Mode: Single TBDR-friendly render pass with optional shader-f16 flat varyings (32B vs 52B)
// 4. Fluid Mode: Optional BG+Ducks pass (skipped when 0 ducks) -> 5 B/px Fluid Depth+Speed pass (r8 + depth32f) ->
//                GPU-Driven strided Thickness w/ quarter-res Early-Z -> Tiled Compute Narrow-Range Filter -> f16/f32 Water Composite

import { FIXED_POINT_MULTIPLIER } from '../common.js?v=20261216b';

// brick_mass cells are scaled by fp * particleMass in p2g_1, so rest-density water is REST_DENSITY * fp per cell
// at every particle count (mirrors mls-mpm.js restDensity)
const REST_DENSITY = 4.0;
const SHELL_DENSITY_FRAC = 0.85;

export class FluidRenderer {
    constructor(
        device, canvas, presentationFormat,
        radius, fov, posBufs,
        renderUniformBuffer, blockBuffer, duckBuffer, gpuCaps = null,
        cellMassBuffer = null, boxX = 228, boxY = 246, boxZ = 318, bins = null, opts = null
    ) {
        this.device = device;
        this.canvas = canvas;
        this.presentationFormat = presentationFormat;
        this.posBufs = posBufs;
        this.renderUniformBuffer = renderUniformBuffer;
        this.blockBuffer = blockBuffer;
        this.duckBuffer = duckBuffer;
        this.gpuCaps = gpuCaps || { subgroups: false, subgroupsMax32: false, subgroupsScan256: false, f16: false, transientAttachment: 0 };
        this.cellMassBuffer = cellMassBuffer;
        this.boxX = Math.trunc(boxX);
        this.boxY = Math.trunc(boxY);
        this.boxZ = Math.trunc(boxZ);
        this.clearColor = { r: 0.89, g: 0.92, b: 0.95, a: 1.0 };
        this.lastParticleCount = -1;
        this.lastCullPosIdx = 0;
        this.cullParamsData = new Uint32Array(4);
        this.hiZParamsData = new Uint32Array(16);
        this.smoothParamsData = new Uint32Array(8);
        this.smoothTilesX = 0;
        this.smoothTilesY = 0;
        this.hiZPadW = 0;
        this.hiZPadH = 0;
        this.hiZMegaW = 0;
        this.hiZMegaH = 0;
        this.hiZGen = 0;
        this.hiZNeedsClear = true;
        this.hiZPyramidBuffer = null;
        this.staticCoverBuffer = null;
        this.sceneCacheValid = false;
        this.cullValid = false;
        this.renderMode = 'particles';
        this.fluidTargetsAllocated = false;
        this.thickStaticDepthValid = false;
        this.fastSmooth = false;
        this.depthCopy = !!opts?.depthCopy;
        this.packedPositions = opts?.packedPositions !== false;
        this.shellCull = opts?.shellCull !== false;
        this.fastCaustics = opts?.fastCaustics !== false;
        this.thickStrideOpt = [2, 4, 8].includes(opts?.thickStride) ? opts.thickStride : 0;
        this.densityScale = opts?.densityScale ?? 1.0;
        this.usingPrepareSubgroups = false;
        this.usingSphereF16 = false;
        this.usingCompositeF16 = false;
        if (!bins || !bins.activeBinsBuffer || !bins.renderBinBoundsBuffer || !bins.b6IndirectBuffer || !(bins.maxActiveBins > 0)) {
            throw new Error('FluidRenderer needs the simulator active bins, bin bounds, b6 indirect buffer and maxActiveBins.');
        }
        this.activeBinsBuffer = bins.activeBinsBuffer;
        this.renderBinBoundsBuffer = bins.renderBinBoundsBuffer;
        this.b6IndirectBuffer = bins.b6IndirectBuffer;
        this.maxActiveBins = bins.maxActiveBins;
        this.groupPermBuffer = bins.groupPermBuffer || null;
        this.ownsRectBuffer = false;
        const posStride = this.packedPositions ? 8 : 16;
        this.particleCapacity = bins.particleCapacity || opts?.particleCapacity || Math.floor(posBufs[0].size / posStride);
        // Bin bounds are trusted only after a live sim frame wrote them for the current particle set
        this.binsValid = false;
    }

    get visibleBuffer() {
        return this.posBufs[this.lastCullPosIdx ^ 1];
    }

    async initialize() {
        const v = '20261216b';
        const [sceneSdf, sceneWgsl, duckWgsl, sphere, spherePrepare, hiZBuild, ssfrWgsl, ssfrSmoothWgsl, binCull] = await Promise.all([
            fetch(`mls-mpm/sceneSdf.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/scene.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/duck.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/sphere.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/spherePrepare.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/hiZBuild.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/ssfr.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/ssfrSmooth.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/binCull.wgsl?v=${v}`).then(r => r.text()),
        ]);

        const blockRe = (name) => new RegExp(`/\\*${name}\\*/[\\s\\S]*?/\\*END_${name}\\*/`);
        const sphereCode = this.packedPositions ? sphere : sphere
            .replace(blockRe('PACKED_PARTICLES_DECL'), '@group(0) @binding(0) var<storage, read> particles: array<vec4f>;')
            .replace(blockRe('PACKED_UNPACK_FNS'), '')
            .replace(blockRe('PACKED_MARK_POS'), 'let p_sim = particles[pid].xyz;')
            .replace(blockRe('PACKED_VS_IN'), '@location(0) view_position: vec3f,')
            .replace(blockRe('PACKED_VS_POS'), '');
        const spherePrepareCode = this.packedPositions ? spherePrepare : spherePrepare
            .replace(blockRe('PACKED_VIS_STRUCT'), 'struct VisibleInstance {\n    view_position: vec3f,\n    packed_color_rim: u32,\n}')
            .replace(blockRe('PACKED_PARTICLES_DECL'), '@group(0) @binding(0) var<storage, read> particles: array<vec4f>;')
            .replace(blockRe('PACKED_UNPACK_FNS'), '')
            .replace(blockRe('PACKED_PREP_VARS'), 'var view_pos = vec3f(0.0);\n    var speed = 0.0;')
            .replace(blockRe('PACKED_PREP_LOAD'), 'let ps = particles[pid];\n            let pos_sim = ps.xyz;\n            speed = ps.w;\n            let real_position = pos_sim + vec3f(0.0, 0.0, uniforms.render_z_offset);\n            view_pos = (uniforms.view_matrix * vec4f(real_position, 1.0)).xyz;')
            .replace(blockRe('PACKED_PREP_PACK'), 'if (is_fluid) {\n            let spd8 = u32(round(clamp(speed * 0.35, 0.0, 1.0) * 255.0));\n            emit_packed = rect | (spd8 << 24u);\n        } else {\n            let color = value_to_color(clamp((speed - 0.45) * 0.32786885, 0.0, 1.0));\n            emit_packed = pack4x8unorm(vec4f(color, speed * 0.35));\n        }')
            .replace(blockRe('PACKED_PREP_EMIT'), 'visible[slot] = VisibleInstance(view_pos, emit_packed);');
        const ssfrCode = this.packedPositions ? ssfrWgsl : ssfrWgsl
            .replace(blockRe('PACKED_SSFR_DECLS'), '')
            .replace(blockRe('PACKED_VS_DEPTH_IN'), '@location(0) view_position: vec3f,')
            .replace(blockRe('PACKED_VS_DEPTH_POS'), '')
            .replace(blockRe('PACKED_VS_THICK_IN'), '@location(0) view_position: vec3f,')
            .replace(blockRe('PACKED_VS_THICK_POS'), '');

        const sceneModule = this.device.createShaderModule({ label: 'scene', code: sceneSdf + '\n' + sceneWgsl });
        const duckModule = this.device.createShaderModule({ label: 'duck', code: duckWgsl });
        const sphereModule = this.device.createShaderModule({ label: 'sphere', code: sphereCode });
        const hiZBuildModule = this.device.createShaderModule({ label: 'hiZBuild', code: hiZBuild });
        const ssfrModule = this.device.createShaderModule({ label: 'ssfr', code: ssfrCode });
        const ssfrSmoothModule = this.device.createShaderModule({ label: 'ssfrSmooth', code: ssfrSmoothWgsl });
        const binCullModule = this.device.createShaderModule({ label: 'binCull', code: binCull });

        if (!this.cellMassBuffer) {
            this.cellMassBuffer = this.device.createBuffer({
                label: 'dummy cell mass buffer',
                size: 242180,
                usage: GPUBufferUsage.STORAGE,
            });
        }

        // --- Dynamic W x H Hi-Z pyramid uniform params + bin cull + submergence probe buffers ---
        this.hiZParamsBuffer = this.device.createBuffer({
            label: 'hi-z params uniform buffer',
            size: 64,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        // [n, 0] header + (start, end) per surviving <= 256-particle sub-chunk
        // Exact upper bound: sum ceil(c_i / 256) <= floor(particleCapacity / 256) + maxActiveBins
        this.survivingBuffer = this.device.createBuffer({
            label: 'surviving bin sub-chunks buffer',
            size: 8 * (1 + Math.floor(this.particleCapacity / 256) + this.maxActiveBins),
            usage: GPUBufferUsage.STORAGE,
        });
        this.survCountBuffer = this.device.createBuffer({
            label: 'surviving sub-chunk counter',
            size: 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.preSurvCountBuffer = this.device.createBuffer({
            label: 'pre-cull surviving sub-chunk counter',
            size: 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.binKeepBuffer = this._createBinKeepBuffer();
        this.survArgsBuffer = this.device.createBuffer({
            label: 'prepare 2D dispatch args',
            size: 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        this.thickArgsBuffer = this.device.createBuffer({
            label: 'thickness drawIndirect buffer',
            size: 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.thickArgsBuffer, 0, new Uint32Array([4, 0, 0, 0]));
        // Per-visible-splat open-tile quad rect (unorm8x4), aliased onto dead groupPermBuffer when available
        if (this.groupPermBuffer && (this.groupPermBuffer.usage & GPUBufferUsage.VERTEX) && (this.groupPermBuffer.usage & GPUBufferUsage.STORAGE) && this.groupPermBuffer.size >= 4 * this.particleCapacity) {
            this.rectBuffer = this.groupPermBuffer;
            this.ownsRectBuffer = false;
        } else {
            this.rectBuffer = this.device.createBuffer({
                label: 'visible splat quad rect buffer',
                size: 4 * this.particleCapacity,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX,
            });
            this.ownsRectBuffer = true;
        }
        this.camWaterBuffer = this.device.createBuffer({
            label: 'camera water submergence probe buffer',
            size: 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        // 16B drawIndirect buffer shared by the sphere and fluid depth passes
        this.drawArgsBuffer = this.device.createBuffer({
            label: 'sphere drawIndirect buffer',
            size: 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        this.device.queue.writeBuffer(this.drawArgsBuffer, 0, new Uint32Array([4, 0, 0, 0]));
        this.cullParamsBuffer = this.device.createBuffer({
            label: 'cull params buffer',
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.smoothTileIndirectBuf = this.device.createBuffer({
            label: 'ssfr smooth tile indirect buffer',
            size: 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.smoothTileIndirectBuf, 0, new Uint32Array([0, 1, 1, 0]));
        this.smoothParamsBuf = this.device.createBuffer({
            label: 'ssfr smooth params uniform buffer',
            size: 32,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        // --- One-time 512x512 Tileable Foam Noise LUT (1 MB, pure TEXTURE_BINDING for lossless compression) ---
        this.foamNoiseTex = this.device.createTexture({
            label: 'ssfr tileable foam LUT',
            size: [512, 512, 1],
            format: 'rgba8unorm',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        this.foamNoiseView = this.foamNoiseTex.createView();

        // --- Shared Scene / Particles Render Layouts ---
        const sceneLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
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
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
            ],
        });
        this.sphereLayout = this.device.createBindGroupLayout({
            entries: this.packedPositions ? [
                { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
            ] : [
                { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
            ],
        });

        // --- Photorealistic SSFR Fluid Mode Layouts ---
        this.linearSampler = this.device.createSampler({
            magFilter: 'linear',
            minFilter: 'linear',
            addressModeU: 'clamp-to-edge',
            addressModeV: 'clamp-to-edge',
        });
        this.repeatSampler = this.device.createSampler({
            magFilter: 'linear',
            minFilter: 'linear',
            addressModeU: 'repeat',
            addressModeV: 'repeat',
        });

        this.ssfrSplatLayout = this.device.createBindGroupLayout({
            entries: this.packedPositions ? [
                { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 13, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
            ] : [
                { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
            ],
        });
        this.staticDownsampleLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 10, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
            ],
        });
        this.ssfrCompositeLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
                { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
                { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
                { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
                { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
                { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
                { binding: 8, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
                { binding: 9, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 11, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
                { binding: 12, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
            ],
        });

        const blitPipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [blitLayout] });
        const duckPipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [duckLayout] });
        const ssfrSplatPipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.ssfrSplatLayout] });
        const ssfrCompositePipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.ssfrCompositeLayout] });

        const boxConstants = {
            box_x: this.boxX,
            box_y: this.boxY,
            box_z: this.boxZ,
            blocks_y: Math.ceil(this.boxY / 8),
            blocks_z: Math.ceil(this.boxZ / 8),
        };
        const probeConstants = {
            ...boxConstants,
            inv_rest_mass_fp: 1.0 / (4.0 * FIXED_POINT_MULTIPLIER),
        };
        const submergeConstants = {
            ...boxConstants,
            submerge_thr: Math.round(0.9 * FIXED_POINT_MULTIPLIER),
            submerge_center_thr: Math.round(1.4 * FIXED_POINT_MULTIPLIER),
        };

        // Explicit shared layout across specialized fluid & particles prepare pipelines (bindings 0..10)
        this.prepareBindGroupLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 10, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            ],
        });
        const preparePipelineLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [this.prepareBindGroupLayout],
        });
        const prepareFluidConstants = { ...submergeConstants, is_fluid: 1 };
        const prepareParticlesConstants = { ...submergeConstants, is_fluid: 0 };

        // Optional feature-gated zero-barrier subgroup compaction prepare pipelines (portable across Wave16/32/64/128)
        let prepareFluidPipe = null;
        let prepareParticlesPipe = null;
        if (this.gpuCaps.subgroups) {
            const sgPackCode = this.packedPositions ? `
        if (is_fluid) {
            let spd8 = min(speed9, 255u);
            emit_packed = rect | (spd8 << 24u);
        } else {
            let speed = f32(speed9) * (1.0 / 89.25);
            let color = value_to_color(clamp((speed - 0.45) * 0.32786885, 0.0, 1.0));
            emit_packed = pack4x8unorm(vec4f(color, speed * 0.35));
        }` : `
        if (is_fluid) {
            let spd8 = u32(round(clamp(speed * 0.35, 0.0, 1.0) * 255.0));
            emit_packed = rect | (spd8 << 24u);
        } else {
            let color = value_to_color(clamp((speed - 0.45) * 0.32786885, 0.0, 1.0));
            emit_packed = pack4x8unorm(vec4f(color, speed * 0.35));
        }`;
            const sgEmitCode = this.packedPositions
                ? 'visible[slot] = VisibleInstance(emit_pid, emit_packed);'
                : 'visible[slot] = VisibleInstance(view_pos, emit_packed);';
            const sgBody = `
    let flag = select(0u, 1u, is_visible);
    let sg_rank = subgroupExclusiveAdd(flag);
    let sg_cnt = subgroupAdd(flag);
    var sg_base = 0u;
    if (subgroupElect() && sg_cnt > 0u) {
        sg_base = atomicAdd(&draw_args[1], sg_cnt);
    }
    if (is_visible) {${sgPackCode}
    }
    let base = subgroupBroadcastFirst(sg_base);
    if (is_visible) {
        let slot = base + sg_rank;
        ${sgEmitCode}
        if (!is_fluid) {
            rects[slot] = rect;
        }
    }`;
            const sgCode = 'enable subgroups;\n' + spherePrepareCode
                .replace(blockRe('WG_DECLS'), '')
                .replace(blockRe('PREP_BUILTIN'), '')
                .replace(blockRe('COMPACT_BODY'), sgBody);
            this.device.pushErrorScope('validation');
            try {
                const mod = this.device.createShaderModule({ label: 'spherePrepare_sg', code: sgCode });
                const [candFluid, candParticles] = await Promise.all([
                    this.device.createComputePipelineAsync({
                        label: 'sphere prepare fluid subgroups pipeline',
                        layout: preparePipelineLayout,
                        compute: { module: mod, entryPoint: 'prepare', constants: prepareFluidConstants },
                    }),
                    this.device.createComputePipelineAsync({
                        label: 'sphere prepare particles subgroups pipeline',
                        layout: preparePipelineLayout,
                        compute: { module: mod, entryPoint: 'prepare', constants: prepareParticlesConstants },
                    }),
                ]);
                const err = await this.device.popErrorScope();
                if (!err) {
                    prepareFluidPipe = candFluid;
                    prepareParticlesPipe = candParticles;
                    this.usingPrepareSubgroups = true;
                } else {
                    console.warn('spherePrepare subgroups fallback:', err.message);
                }
            } catch (e) {
                await this.device.popErrorScope().catch(() => {});
                console.warn('spherePrepare subgroups fallback:', e);
            }
        }

        // Particle Mode splats: 8B (packed) or 16B (legacy) VisibleInstance (slot 0) + parallel 4B open-tile quad rect (slot 1)
        const splatVertexBuffers = this.packedPositions ? [
            {
                arrayStride: 8,
                stepMode: 'instance',
                attributes: [
                    { shaderLocation: 0, offset: 0, format: 'uint32' },
                    { shaderLocation: 1, offset: 4, format: 'unorm8x4' },
                ],
            },
            {
                arrayStride: 4,
                stepMode: 'instance',
                attributes: [{ shaderLocation: 2, offset: 0, format: 'unorm8x4' }],
            },
        ] : [
            {
                arrayStride: 16,
                stepMode: 'instance',
                attributes: [
                    { shaderLocation: 0, offset: 0, format: 'float32x3' },
                    { shaderLocation: 1, offset: 12, format: 'unorm8x4' },
                ],
            },
            {
                arrayStride: 4,
                stepMode: 'instance',
                attributes: [{ shaderLocation: 2, offset: 0, format: 'unorm8x4' }],
            },
        ];
        // Fluid Mode splats: single 8B (packed) or 16B (legacy) VisibleInstance stream (24-bit rect + 8-bit speed packed in uint32)
        const fluidDepthVertexBuffers = this.packedPositions ? [
            {
                arrayStride: 8,
                stepMode: 'instance',
                attributes: [
                    { shaderLocation: 0, offset: 0, format: 'uint32' },
                    { shaderLocation: 1, offset: 4, format: 'uint32' },
                ],
            },
        ] : [
            {
                arrayStride: 16,
                stepMode: 'instance',
                attributes: [
                    { shaderLocation: 0, offset: 0, format: 'float32x3' },
                    { shaderLocation: 1, offset: 12, format: 'uint32' },
                ],
            },
        ];

        const compositeConstants = { fast_caustics: this.fastCaustics ? 1 : 0 };

        // Optional feature-gated f16 sphere & SSFR composite pipelines
        let spherePipe = null;
        let compositePipe = null;
        const spherePipeLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.sphereLayout] });
        if (this.gpuCaps.f16) {
            const f16SphereCode = 'enable f16;\n' + sphereCode
                .replace(blockRe('F16_COLOR_T'), 'vec4h')
                .replace(blockRe('F16_COLOR_OUT'), 'vec4h(vec3h(color_rim.rgb * uniforms.fluid_params.x), f16(color_rim.a * uniforms.fluid_params.y * rim_fade))')
                .replace(blockRe('F16_FS_SHADE'), `let ca = f16(uniforms.fluid_params.z);
    let sa = f16(uniforms.fluid_params.w);
    let l1s = vec3h(LIGHT1_SCALED);
    let l2s = vec3h(LIGHT2_SCALED);
    let l1 = vec3h(l1s.x * ca - l1s.z * sa, l1s.y, l1s.x * sa + l1s.z * ca);
    let l2 = vec3h(l2s.x * ca - l2s.z * sa, l2s.y, l2s.x * sa + l2s.z * ca);
    let normal = vec3h(vec2h(normalxy), f16(normalz));
    let total_lighting = 0.4h
        + max(0.0h, dot(normal, l1))
        + max(0.0h, dot(normal, l2))
        + max(0.0h, dot(normal, vec3h(LIGHT3_SCALED)));

    let rim_base = 1.0h - f16(normalz);
    let rim_lighting = rim_base * rim_base * input.color_rim.a;

    return FragmentOutput(
        vec4f(vec3f(input.color_rim.rgb * total_lighting + vec3h(rim_lighting)), 1.0),
        frag_depth,
    );`);
            this.device.pushErrorScope('validation');
            try {
                const mod = this.device.createShaderModule({ label: 'sphere_f16', code: f16SphereCode });
                const cand = await this.device.createRenderPipelineAsync({
                    label: 'sphere f16 pipeline',
                    layout: spherePipeLayout,
                    vertex: {
                        module: mod,
                        entryPoint: 'vs',
                        buffers: splatVertexBuffers,
                    },
                    fragment: { module: mod, entryPoint: 'fs', targets: [{ format: this.presentationFormat }] },
                    primitive: { topology: 'triangle-strip' },
                    depthStencil: { depthWriteEnabled: true, depthCompare: 'greater', format: 'depth32float' },
                });
                const err = await this.device.popErrorScope();
                if (!err) {
                    spherePipe = cand;
                    this.usingSphereF16 = true;
                } else {
                    console.warn('sphere f16 fallback:', err.message);
                }
            } catch (e) {
                await this.device.popErrorScope().catch(() => {});
                console.warn('sphere f16 fallback:', e);
            }

            const f16SsfrCode = 'enable f16;\n' + ssfrCode.replace(
                blockRe('COMP_F16_ALIAS'),
                'alias cf = f16;\nalias c3 = vec3h;',
            );
            this.device.pushErrorScope('validation');
            try {
                const mod = this.device.createShaderModule({ label: 'ssfr_composite_f16', code: f16SsfrCode });
                const cand = await this.device.createRenderPipelineAsync({
                    label: 'ssfr photorealistic water composite f16 pipeline',
                    layout: ssfrCompositePipelineLayout,
                    vertex: { module: mod, entryPoint: 'vs_composite' },
                    fragment: {
                        module: mod,
                        entryPoint: 'fs_composite',
                        constants: compositeConstants,
                        targets: [{ format: this.presentationFormat }],
                    },
                    primitive: { topology: 'triangle-list' },
                });
                const err = await this.device.popErrorScope();
                if (!err) {
                    compositePipe = cand;
                    this.usingCompositeF16 = true;
                } else {
                    console.warn('ssfr composite f16 fallback:', err.message);
                }
            } catch (e) {
                await this.device.popErrorScope().catch(() => {});
                console.warn('ssfr composite f16 fallback:', e);
            }
        }

        const prepareModule = (prepareFluidPipe && prepareParticlesPipe) ? null : this.device.createShaderModule({ label: 'spherePrepare', code: spherePrepareCode });

        const isHighCapacity = this.particleCapacity >= 6000000;
        const thick = this._thickConfig(isHighCapacity);

        this._hiZBuildModule = hiZBuildModule;
        this._ssfrModule = ssfrModule;
        this._ssfrSplatPipelineLayout = ssfrSplatPipelineLayout;
        this._isHighCapacity = isHighCapacity;
        this._thickStride = thick.stride;

        [
            this.probeCamWaterPipeline,
            this.markPipeline,
            this.markBinsPipeline,
            this.bakeStaticCoverPipeline,
            this.buildCoarsePipeline,
            this.binCullPipeline,
            this.binCullKeptPipeline,
            this.binPreCullPipeline,
            this.finalizeSurvivePipeline,
            this.finalizeThickPipeline,
            this.prepareFluidPipeline,
            this.prepareParticlesPipeline,
            this.bakeFoamLutPipeline,
            this.scenePipeline,
            this.blitPipeline,
            this.duckPipeline,
            this.spherePipeline,
            this.fluidDepthPipeline,
            this.downsampleStaticDepthPipeline,
            this.fluidThickPipeline,
            this.smoothClassifyPipeline,
            this.smoothFinalizePipeline,
            this.smoothH2Pipeline,
            this.smoothV2Pipeline,
            this.smoothHV1Pipeline,
            this.fluidCompositePipeline,
        ] = await Promise.all([
            this.device.createComputePipelineAsync({
                label: 'probe camera water pipeline',
                layout: 'auto',
                compute: { module: hiZBuildModule, entryPoint: 'probe_cam_water', constants: probeConstants },
            }),
            this.device.createComputePipelineAsync({
                label: 'sphere mark pipeline',
                layout: 'auto',
                compute: { module: sphereModule, entryPoint: 'mark', constants: submergeConstants },
            }),
            this.device.createComputePipelineAsync({
                label: 'sphere mark surviving bins pipeline',
                layout: 'auto',
                compute: { module: sphereModule, entryPoint: 'mark_bins', constants: submergeConstants },
            }),
            this.device.createComputePipelineAsync({
                label: 'bake static cover pipeline',
                layout: 'auto',
                compute: { module: hiZBuildModule, entryPoint: 'bake_static_cover' },
            }),
            this.device.createComputePipelineAsync({
                label: 'sphere build_coarse pipeline',
                layout: 'auto',
                compute: { module: hiZBuildModule, entryPoint: 'build_coarse' },
            }),
            this.device.createComputePipelineAsync({
                label: 'row-slab bin cull pipeline',
                layout: 'auto',
                compute: { module: binCullModule, entryPoint: 'bin_cull' },
            }),
            this.device.createComputePipelineAsync({
                label: 'row-slab bin cull (pre-culled) pipeline',
                layout: 'auto',
                compute: { module: binCullModule, entryPoint: 'bin_cull_kept' },
            }),
            this.device.createComputePipelineAsync({
                label: 'frustum + buried-interior bin pre-cull pipeline',
                layout: 'auto',
                compute: { module: binCullModule, entryPoint: 'bin_pre_cull', constants: boxConstants },
            }),
            this.device.createComputePipelineAsync({
                label: 'finalize surviving args pipeline',
                layout: 'auto',
                compute: { module: hiZBuildModule, entryPoint: 'finalize_survive_args' },
            }),
            this.device.createComputePipelineAsync({
                label: 'finalize thickness args pipeline',
                layout: 'auto',
                compute: { module: hiZBuildModule, entryPoint: 'finalize_thick_args', constants: { thick_stride_shift: thick.shift } },
            }),
            prepareFluidPipe ? Promise.resolve(prepareFluidPipe) : this.device.createComputePipelineAsync({
                label: 'sphere prepare fluid pipeline',
                layout: preparePipelineLayout,
                compute: { module: prepareModule, entryPoint: 'prepare', constants: prepareFluidConstants },
            }),
            prepareParticlesPipe ? Promise.resolve(prepareParticlesPipe) : this.device.createComputePipelineAsync({
                label: 'sphere prepare particles pipeline',
                layout: preparePipelineLayout,
                compute: { module: prepareModule, entryPoint: 'prepare', constants: prepareParticlesConstants },
            }),
            this.device.createComputePipelineAsync({
                label: 'bake foam LUT pipeline',
                layout: 'auto',
                compute: { module: hiZBuildModule, entryPoint: 'bake_foam_lut' },
            }),
            this.device.createRenderPipelineAsync({
                label: 'cached deck + wood planks pipeline',
                layout: this.device.createPipelineLayout({ bindGroupLayouts: [sceneLayout] }),
                vertex: { module: sceneModule, entryPoint: 'vs_scene' },
                fragment: {
                    module: sceneModule,
                    entryPoint: 'fs_opaque',
                    targets: [{ format: this.presentationFormat }],
                },
                primitive: { topology: 'triangle-list' },
                depthStencil: { depthWriteEnabled: true, depthCompare: 'always', format: 'depth32float' },
            }),
            this.device.createRenderPipelineAsync({
                label: 'static scene color+depth blit pipeline',
                layout: blitPipelineLayout,
                vertex: { module: sceneModule, entryPoint: 'vs' },
                fragment: {
                    module: sceneModule,
                    entryPoint: 'fs_blit',
                    targets: [{ format: this.presentationFormat }],
                },
                primitive: { topology: 'triangle-list' },
                depthStencil: { depthWriteEnabled: true, depthCompare: 'always', format: 'depth32float' },
            }),
            this.device.createRenderPipelineAsync({
                label: 'local-space rubber ducks pipeline',
                layout: duckPipelineLayout,
                vertex: { module: duckModule, entryPoint: 'vs' },
                fragment: {
                    module: duckModule,
                    entryPoint: 'fs',
                    targets: [{ format: this.presentationFormat }],
                },
                primitive: { topology: 'triangle-list', cullMode: 'front' },
                depthStencil: { depthWriteEnabled: true, depthCompare: 'greater', format: 'depth32float' },
            }),
            spherePipe ? Promise.resolve(spherePipe) : this.device.createRenderPipelineAsync({
                label: 'sphere pipeline',
                layout: spherePipeLayout,
                vertex: {
                    module: sphereModule,
                    entryPoint: 'vs',
                    buffers: splatVertexBuffers,
                },
                fragment: {
                    module: sphereModule,
                    entryPoint: 'fs',
                    targets: [{ format: this.presentationFormat }],
                },
                primitive: { topology: 'triangle-strip' },
                depthStencil: { depthWriteEnabled: true, depthCompare: 'greater', format: 'depth32float' },
            }),
            this.device.createRenderPipelineAsync({
                label: 'ssfr fluid depth+speed pipeline',
                layout: ssfrSplatPipelineLayout,
                vertex: {
                    module: ssfrModule,
                    entryPoint: 'vs_depth',
                    buffers: fluidDepthVertexBuffers,
                },
                fragment: {
                    module: ssfrModule,
                    entryPoint: 'fs_depth',
                    targets: [{ format: 'r8unorm' }],
                },
                primitive: { topology: 'triangle-strip' },
                depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
            }),
            this.device.createRenderPipelineAsync({
                label: 'ssfr downsample static depth pipeline',
                layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.staticDownsampleLayout] }),
                vertex: { module: ssfrModule, entryPoint: 'vs_fullscreen' },
                fragment: {
                    module: ssfrModule,
                    entryPoint: 'fs_downsample_static_depth',
                    targets: [],
                },
                primitive: { topology: 'triangle-list' },
                depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
            }),
            this.device.createRenderPipelineAsync({
                label: 'ssfr half-res additive thickness pipeline',
                layout: ssfrSplatPipelineLayout,
                vertex: {
                    module: ssfrModule,
                    entryPoint: 'vs_thick',
                    constants: { thick_stride_mult: thick.mult },
                    buffers: [{
                        arrayStride: thick.bytes,
                        stepMode: 'instance',
                        attributes: [
                            { shaderLocation: 0, offset: 0, format: this.packedPositions ? 'uint32' : 'float32x3' },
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
                depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater' },
            }),
            this.device.createComputePipelineAsync({
                label: 'ssfr smooth classify_tiles pipeline',
                layout: 'auto',
                compute: { module: ssfrSmoothModule, entryPoint: 'classify_tiles' },
            }),
            this.device.createComputePipelineAsync({
                label: 'ssfr smooth finalize_smooth_args pipeline',
                layout: 'auto',
                compute: { module: ssfrSmoothModule, entryPoint: 'finalize_smooth_args' },
            }),
            this.device.createComputePipelineAsync({
                label: 'ssfr smooth_h2 pipeline',
                layout: 'auto',
                compute: { module: ssfrSmoothModule, entryPoint: 'smooth_h2' },
            }),
            this.device.createComputePipelineAsync({
                label: 'ssfr smooth_v2 pipeline',
                layout: 'auto',
                compute: { module: ssfrSmoothModule, entryPoint: 'smooth_v2' },
            }),
            this.device.createComputePipelineAsync({
                label: 'ssfr smooth_hv1_fused pipeline',
                layout: 'auto',
                compute: { module: ssfrSmoothModule, entryPoint: 'smooth_hv1_fused' },
            }),
            compositePipe ? Promise.resolve(compositePipe) : this.device.createRenderPipelineAsync({
                label: 'ssfr photorealistic water composite pipeline',
                layout: ssfrCompositePipelineLayout,
                vertex: { module: ssfrModule, entryPoint: 'vs_composite' },
                fragment: {
                    module: ssfrModule,
                    entryPoint: 'fs_composite',
                    constants: compositeConstants,
                    targets: [{ format: this.presentationFormat }],
                },
                primitive: { topology: 'triangle-list' },
            }),
        ]);

        // Bake 512x512 tileable foam noise LUT into staging texture, copy to pure TEXTURE_BINDING for lossless compression
        {
            const tempLutTex = this.device.createTexture({
                label: 'ssfr tileable foam LUT staging',
                size: [512, 512, 1],
                format: 'rgba8unorm',
                usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
            });
            const lutBG = this.device.createBindGroup({
                layout: this.bakeFoamLutPipeline.getBindGroupLayout(0),
                entries: [{ binding: 6, resource: tempLutTex.createView() }],
            });
            const enc = this.device.createCommandEncoder();
            const pass = enc.beginComputePass();
            pass.setPipeline(this.bakeFoamLutPipeline);
            pass.setBindGroup(0, lutBG);
            pass.dispatchWorkgroups(32, 32, 1);
            pass.end();
            enc.copyTextureToTexture(
                { texture: tempLutTex },
                { texture: this.foamNoiseTex },
                [512, 512, 1],
            );
            this.device.queue.submit([enc.finish()]);
            tempLutTex.destroy();
        }

        this.probeCamWaterBindGroup = this.device.createBindGroup({
            layout: this.probeCamWaterPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 10, resource: { buffer: this.cellMassBuffer } },
                { binding: 11, resource: { buffer: this.camWaterBuffer } },
            ],
        });
        this.finalizeThickBindGroup = this.device.createBindGroup({
            layout: this.finalizeThickPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 15, resource: { buffer: this.drawArgsBuffer } },
                { binding: 16, resource: { buffer: this.camWaterBuffer } },
                { binding: 17, resource: { buffer: this.thickArgsBuffer } },
            ],
        });
        this._rebuildFinalizeSurviveBindGroups();
        this.smoothFinalizeBG = this.device.createBindGroup({
            layout: this.smoothFinalizePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 7, resource: { buffer: this.smoothTileIndirectBuf } },
            ],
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
        this._rebuildParticleRenderBindGroups();

        // Hoisted reusable pass descriptors (zero per-frame JS allocations)
        this._cachePassDesc = {
            colorAttachments: [{ view: null, clearValue: this.clearColor, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: null, depthClearValue: 0.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        };
        this._downsampleStaticDepthPassDesc = {
            colorAttachments: [],
            depthStencilAttachment: { view: null, depthClearValue: 0.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        };
        this._mainPassDesc = {
            colorAttachments: [{ view: null, clearValue: this.clearColor, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: null, depthClearValue: 0.0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
        };
        this._bgDucksPassDesc = {
            colorAttachments: [{ view: null, clearValue: this.clearColor, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: null, depthClearValue: 0.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        };
        this._fluidDepthPassDescClear = {
            colorAttachments: [{ view: null, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: null, depthClearValue: 0.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        };
        this._fluidDepthPassDescLoad = {
            colorAttachments: [{ view: null, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: null, depthLoadOp: 'load', depthStoreOp: 'store' },
        };
        this._fluidThickPassDesc = {
            colorAttachments: [{ view: null, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: null, depthLoadOp: 'load', depthStoreOp: 'store' },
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

    setFastSmooth(on) {
        this.fastSmooth = !!on;
    }

    setShellCull(on) {
        this.shellCull = !!on;
    }

    // Informational: cell mass is normalized by particleMass, so the shell threshold does not scale with density
    setDensityScale(scale) {
        if (Number.isFinite(scale) && scale > 0) this.densityScale = scale;
    }

    get shellMassThreshold() {
        return Math.round(SHELL_DENSITY_FRAC * REST_DENSITY * FIXED_POINT_MULTIPLIER);
    }

    // Thickness splats every stride-th visible record; thickness per splat scales by stride / 2 to keep absorption
    _thickConfig(isHighCapacity) {
        const stride = this.thickStrideOpt || (isHighCapacity ? 4 : 2);
        const visStrideBytes = this.packedPositions ? 8 : 16;
        return { stride, shift: Math.log2(stride), mult: stride / 2, bytes: visStrideBytes * stride };
    }

    _createBinKeepBuffer() {
        this.binKeepCapacity = this.maxActiveBins;
        return this.device.createBuffer({
            label: 'bin pre-cull keep flags',
            size: 4 * Math.max(1, this.maxActiveBins),
            usage: GPUBufferUsage.STORAGE,
        });
    }

    _rebuildFinalizeSurviveBindGroups() {
        const make = (countBuffer) => this.device.createBindGroup({
            layout: this.finalizeSurvivePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 12, resource: { buffer: countBuffer } },
                { binding: 13, resource: { buffer: this.survivingBuffer } },
                { binding: 14, resource: { buffer: this.survArgsBuffer } },
            ],
        });
        this.finalizeSurviveBindGroup = make(this.survCountBuffer);
        this.finalizePreSurviveBindGroup = make(this.preSurvCountBuffer);
    }

    _rebuildDuckBindGroup() {
        if (!this.cachedDepthView) return;
        this.duckBindGroup = this.device.createBindGroup({
            layout: this.duckLayout,
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.duckBuffer } },
                { binding: 2, resource: this.cachedDepthView },
            ],
        });
    }

    setDuckBuffer(newDuckBuffer) {
        this.duckBuffer = newDuckBuffer;
        this._rebuildDuckBindGroup();
    }

    _rebuildParticleRenderBindGroups() {
        if (!this.sphereLayout || !this.ssfrSplatLayout) return;
        if (this.packedPositions) {
            this.sphereBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
                layout: this.sphereLayout,
                entries: [
                    { binding: 0, resource: { buffer: this.posBufs[idx] } },
                    { binding: 1, resource: { buffer: this.renderUniformBuffer } },
                ],
            }));
            this.ssfrSplatBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
                layout: this.ssfrSplatLayout,
                entries: [
                    { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                    { binding: 13, resource: { buffer: this.posBufs[idx] } },
                ],
            }));
        } else {
            const sphereBG = this.device.createBindGroup({
                layout: this.sphereLayout,
                entries: [{ binding: 1, resource: { buffer: this.renderUniformBuffer } }],
            });
            this.sphereBindGroups = [sphereBG, sphereBG];
            const ssfrSplatBG = this.device.createBindGroup({
                layout: this.ssfrSplatLayout,
                entries: [{ binding: 0, resource: { buffer: this.renderUniformBuffer } }],
            });
            this.ssfrSplatBindGroups = [ssfrSplatBG, ssfrSplatBG];
        }
    }

    setParticleBuffers(posBufs, cellMassBuffer, bins, particleCapacity) {
        const oldSurviving = this.survivingBuffer;
        const oldRect = this.ownsRectBuffer ? this.rectBuffer : null;
        let oldBinKeep = null;

        this.posBufs = posBufs;
        if (cellMassBuffer) this.cellMassBuffer = cellMassBuffer;
        this.activeBinsBuffer = bins.activeBinsBuffer;
        this.renderBinBoundsBuffer = bins.renderBinBoundsBuffer;
        this.b6IndirectBuffer = bins.b6IndirectBuffer;
        this.maxActiveBins = bins.maxActiveBins;
        this.groupPermBuffer = bins.groupPermBuffer || null;
        const posStride = this.packedPositions ? 8 : 16;
        this.particleCapacity = particleCapacity || bins?.particleCapacity || Math.floor(posBufs[0].size / posStride);

        this.survivingBuffer = this.device.createBuffer({
            label: 'surviving bin sub-chunks buffer',
            size: 8 * (1 + Math.floor(this.particleCapacity / 256) + this.maxActiveBins),
            usage: GPUBufferUsage.STORAGE,
        });
        if (this.maxActiveBins > this.binKeepCapacity) {
            oldBinKeep = this.binKeepBuffer;
            this.binKeepBuffer = this._createBinKeepBuffer();
        }

        if (this.groupPermBuffer && (this.groupPermBuffer.usage & GPUBufferUsage.VERTEX) && (this.groupPermBuffer.usage & GPUBufferUsage.STORAGE) && this.groupPermBuffer.size >= 4 * this.particleCapacity) {
            this.rectBuffer = this.groupPermBuffer;
            this.ownsRectBuffer = false;
        } else {
            this.rectBuffer = this.device.createBuffer({
                label: 'visible splat quad rect buffer',
                size: 4 * this.particleCapacity,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX,
            });
            this.ownsRectBuffer = true;
        }

        this.probeCamWaterBindGroup = this.device.createBindGroup({
            layout: this.probeCamWaterPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 10, resource: { buffer: this.cellMassBuffer } },
                { binding: 11, resource: { buffer: this.camWaterBuffer } },
            ],
        });
        this._rebuildFinalizeSurviveBindGroups();
        this._rebuildParticleRenderBindGroups();
        if (this.hiZPyramidBuffer) {
            this._rebuildHiZBindGroups();
        }

        const isHighCapacity = this.particleCapacity >= 6000000;
        const thick = this._thickConfig(isHighCapacity);
        if (thick.stride !== this._thickStride) {
            this.finalizeThickPipeline = this.device.createComputePipeline({
                label: 'finalize thickness args pipeline',
                layout: 'auto',
                compute: { module: this._hiZBuildModule, entryPoint: 'finalize_thick_args', constants: { thick_stride_shift: thick.shift } },
            });
            this.fluidThickPipeline = this.device.createRenderPipeline({
                label: 'ssfr half-res additive thickness pipeline',
                layout: this._ssfrSplatPipelineLayout,
                vertex: {
                    module: this._ssfrModule,
                    entryPoint: 'vs_thick',
                    constants: { thick_stride_mult: thick.mult },
                    buffers: [{
                        arrayStride: thick.bytes,
                        stepMode: 'instance',
                        attributes: [
                            { shaderLocation: 0, offset: 0, format: this.packedPositions ? 'uint32' : 'float32x3' },
                        ],
                    }],
                },
                fragment: {
                    module: this._ssfrModule,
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
                depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater' },
            });
            this.finalizeThickBindGroup = this.device.createBindGroup({
                layout: this.finalizeThickPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 15, resource: { buffer: this.drawArgsBuffer } },
                    { binding: 16, resource: { buffer: this.camWaterBuffer } },
                    { binding: 17, resource: { buffer: this.thickArgsBuffer } },
                ],
            });
            this._thickStride = thick.stride;
        }
        this._isHighCapacity = isHighCapacity;

        this.lastCullPosIdx = 0;
        this.invalidateCull();
        if (oldSurviving || oldRect || oldBinKeep) {
            this.device.queue.onSubmittedWorkDone().then(() => {
                oldSurviving?.destroy();
                oldRect?.destroy();
                oldBinKeep?.destroy();
            }).catch(() => {});
        }
    }

    invalidateSceneCache() {
        this.sceneCacheValid = false;
    }

    invalidateCull() {
        this.cullValid = false;
    }

    // Called on river reset: bin bounds stay untrusted until the next live sim frame rewrites them
    invalidateBins() {
        this.binsValid = false;
    }

    destroyFluidTargets() {
        if (!this.fluidTargetsAllocated) return;
        this.bgColorTex.destroy();
        this.bgDepthZTex.destroy();
        this.fluidZTex.destroy();
        this.fluidDepthA.destroy();
        this.fluidDepthB.destroy();
        this.fluidSpeedA.destroy();
        this.fluidSpeedBufA.destroy();
        this.fluidSpeedBufB.destroy();
        this.smoothTileMaskBuf.destroy();
        this.smoothActiveTilesBuf.destroy();
        this.thickTex.destroy();
        this.thickStaticDepthTex.destroy();
        this.fluidTargetsAllocated = false;
        this.thickStaticDepthValid = false;
    }

    allocateFluidTargets(w, h) {
        this.destroyFluidTargets();
        const hw = Math.max(1, w >> 1);
        const hh = Math.max(1, h >> 1);
        const tilesX = Math.ceil(w / 16);
        const tilesY = Math.ceil(h / 16);
        const numTiles = tilesX * tilesY;
        const speedRowWords = Math.ceil(w / 4);

        this.smoothTilesX = tilesX;
        this.smoothTilesY = tilesY;
        const sp = this.smoothParamsData;
        sp[0] = w;
        sp[1] = h;
        sp[2] = tilesX;
        sp[3] = tilesY;
        sp[4] = speedRowWords;
        sp[5] = 0;
        sp[6] = 0;
        sp[7] = 0;
        this.device.queue.writeBuffer(this.smoothParamsBuf, 0, sp);

        this.bgColorTex = this.device.createTexture({
            label: 'ssfr offscreen bg color',
            size: [w, h, 1],
            format: this.presentationFormat,
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.bgDepthZTex = this.device.createTexture({
            label: 'ssfr offscreen bg depth (depth32f)',
            size: [w, h, 1],
            format: 'depth32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
        });
        this.fluidZTex = this.device.createTexture({
            label: 'ssfr fluid hardware depth',
            size: [w, h, 1],
            format: 'depth32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        this.fluidDepthA = this.device.createTexture({
            label: 'ssfr fluid linear depth A',
            size: [w, h, 1],
            format: 'r32float',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
        });
        this.fluidDepthB = this.device.createTexture({
            label: 'ssfr fluid linear depth B',
            size: [w, h, 1],
            format: 'r32float',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
        });
        this.fluidSpeedA = this.device.createTexture({
            label: 'ssfr fluid speed A',
            size: [w, h, 1],
            format: 'r8unorm',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        const speedBufBytes = Math.max(4, speedRowWords * h * 4);
        this.fluidSpeedBufB = this.device.createBuffer({
            label: 'ssfr fluid speed packed buffer B',
            size: speedBufBytes,
            usage: GPUBufferUsage.STORAGE,
        });
        this.fluidSpeedBufA = this.device.createBuffer({
            label: 'ssfr fluid speed packed buffer A',
            size: speedBufBytes,
            usage: GPUBufferUsage.STORAGE,
        });
        const tileBufBytes = Math.max(4, numTiles * 4);
        this.smoothTileMaskBuf = this.device.createBuffer({
            label: 'ssfr smooth tile mask buffer',
            size: tileBufBytes,
            usage: GPUBufferUsage.STORAGE,
        });
        this.smoothActiveTilesBuf = this.device.createBuffer({
            label: 'ssfr smooth active tiles buffer',
            size: tileBufBytes,
            usage: GPUBufferUsage.STORAGE,
        });
        this.thickTex = this.device.createTexture({
            label: 'ssfr half-res thickness',
            size: [hw, hh, 1],
            format: 'r16float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.thickStaticDepthTex = this.device.createTexture({
            label: 'ssfr half-res static depth',
            size: [hw, hh, 1],
            format: 'depth32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });

        this.bgColorView = this.bgColorTex.createView();
        this.bgDepthZView = this.bgDepthZTex.createView();
        this.fluidZView = this.fluidZTex.createView();
        this.fluidDepthAView = this.fluidDepthA.createView();
        this.fluidDepthBView = this.fluidDepthB.createView();
        this.fluidSpeedAView = this.fluidSpeedA.createView();
        this.thickView = this.thickTex.createView();
        this.thickStaticDepthView = this.thickStaticDepthTex.createView();

        const bgDepthViews = [this.cachedDepthView, this.bgDepthZView];
        this.smoothClassifyBG = bgDepthViews.map((bgDepthView) => this.device.createBindGroup({
            layout: this.smoothClassifyPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.smoothParamsBuf } },
                { binding: 5, resource: { buffer: this.smoothTileMaskBuf } },
                { binding: 6, resource: { buffer: this.smoothActiveTilesBuf } },
                { binding: 7, resource: { buffer: this.smoothTileIndirectBuf } },
                { binding: 13, resource: this.fluidZView },
                { binding: 14, resource: bgDepthView },
            ],
        }));
        this.smoothH2BG = bgDepthViews.map((bgDepthView) => this.device.createBindGroup({
            layout: this.smoothH2Pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.smoothParamsBuf } },
                { binding: 3, resource: this.fluidSpeedAView },
                { binding: 4, resource: this.fluidDepthBView },
                { binding: 9, resource: { buffer: this.smoothActiveTilesBuf } },
                { binding: 11, resource: { buffer: this.fluidSpeedBufB } },
                { binding: 12, resource: { buffer: this.smoothTileIndirectBuf } },
                { binding: 13, resource: this.fluidZView },
                { binding: 14, resource: bgDepthView },
            ],
        }));
        this.smoothV2BG = this.device.createBindGroup({
            layout: this.smoothV2Pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.smoothParamsBuf } },
                { binding: 2, resource: this.fluidDepthBView },
                { binding: 4, resource: this.fluidDepthAView },
                { binding: 8, resource: { buffer: this.smoothTileMaskBuf } },
                { binding: 9, resource: { buffer: this.smoothActiveTilesBuf } },
                { binding: 10, resource: { buffer: this.fluidSpeedBufB } },
                { binding: 11, resource: { buffer: this.fluidSpeedBufA } },
                { binding: 12, resource: { buffer: this.smoothTileIndirectBuf } },
            ],
        });
        this.smoothHV1BG = this.device.createBindGroup({
            layout: this.smoothHV1Pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.smoothParamsBuf } },
                { binding: 2, resource: this.fluidDepthAView },
                { binding: 4, resource: this.fluidDepthBView },
                { binding: 8, resource: { buffer: this.smoothTileMaskBuf } },
                { binding: 9, resource: { buffer: this.smoothActiveTilesBuf } },
                { binding: 12, resource: { buffer: this.smoothTileIndirectBuf } },
            ],
        });

        const bgPairs = [
            [this.cachedColorView, this.cachedDepthView],
            [this.bgColorView, this.bgDepthZView],
        ];
        const makeCompositeBG = (depthView, bgColorView, bgDepthView) => this.device.createBindGroup({
            layout: this.ssfrCompositeLayout,
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: depthView },
                { binding: 2, resource: { buffer: this.smoothTileMaskBuf } },
                { binding: 3, resource: bgColorView },
                { binding: 4, resource: bgDepthView },
                { binding: 5, resource: this.thickView },
                { binding: 6, resource: this.linearSampler },
                { binding: 7, resource: this.foamNoiseView },
                { binding: 8, resource: this.repeatSampler },
                { binding: 9, resource: { buffer: this.camWaterBuffer } },
                { binding: 11, resource: { buffer: this.fluidSpeedBufA } },
                { binding: 12, resource: { buffer: this.smoothParamsBuf } },
            ],
        });
        this.ssfrCompositeBindGroupFull = bgPairs.map(([c, d]) => makeCompositeBG(this.fluidDepthBView, c, d));
        this.ssfrCompositeBindGroupFast = bgPairs.map(([c, d]) => makeCompositeBG(this.fluidDepthAView, c, d));

        this._bgDucksPassDesc.colorAttachments[0].view = this.bgColorView;
        this._bgDucksPassDesc.depthStencilAttachment.view = this.bgDepthZView;
        this._fluidDepthPassDescClear.colorAttachments[0].view = this.fluidSpeedAView;
        this._fluidDepthPassDescClear.depthStencilAttachment.view = this.fluidZView;
        this._fluidDepthPassDescLoad.colorAttachments[0].view = this.fluidSpeedAView;
        this._fluidDepthPassDescLoad.depthStencilAttachment.view = this.fluidZView;
        this._fluidThickPassDesc.colorAttachments[0].view = this.thickView;
        this._fluidThickPassDesc.depthStencilAttachment.view = this.thickStaticDepthView;
        this._downsampleStaticDepthPassDesc.depthStencilAttachment.view = this.thickStaticDepthView;
        this.fluidTargetsAllocated = true;
        this.thickStaticDepthValid = false;
    }

    _rebuildHiZBindGroups() {
        this.markBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.markPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.renderUniformBuffer } },
                { binding: 2, resource: { buffer: this.cullParamsBuffer } },
                { binding: 3, resource: { buffer: this.hiZPyramidBuffer } },
                { binding: 7, resource: { buffer: this.camWaterBuffer } },
                { binding: 8, resource: { buffer: this.cellMassBuffer } },
                { binding: 9, resource: { buffer: this.hiZParamsBuffer } },
            ],
        }));
        this.markBinsBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.markBinsPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.renderUniformBuffer } },
                { binding: 2, resource: { buffer: this.cullParamsBuffer } },
                { binding: 3, resource: { buffer: this.hiZPyramidBuffer } },
                { binding: 4, resource: { buffer: this.survivingBuffer } },
                { binding: 7, resource: { buffer: this.camWaterBuffer } },
                { binding: 8, resource: { buffer: this.cellMassBuffer } },
                { binding: 9, resource: { buffer: this.hiZParamsBuffer } },
            ],
        }));
        this.buildCoarseBindGroup = this.device.createBindGroup({
            layout: this.buildCoarsePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 2, resource: { buffer: this.staticCoverBuffer } },
                { binding: 3, resource: { buffer: this.hiZPyramidBuffer } },
                { binding: 7, resource: { buffer: this.hiZParamsBuffer } },
            ],
        });
        this.binCullBindGroup = this.device.createBindGroup({
            layout: this.binCullPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.camWaterBuffer } },
                { binding: 2, resource: { buffer: this.activeBinsBuffer } },
                { binding: 3, resource: { buffer: this.renderBinBoundsBuffer } },
                { binding: 4, resource: { buffer: this.hiZPyramidBuffer } },
                { binding: 5, resource: { buffer: this.b6IndirectBuffer } },
                { binding: 6, resource: { buffer: this.survivingBuffer } },
                { binding: 7, resource: { buffer: this.survCountBuffer } },
                { binding: 8, resource: { buffer: this.hiZParamsBuffer } },
            ],
        });
        this.binCullKeptBindGroup = this.device.createBindGroup({
            layout: this.binCullKeptPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.camWaterBuffer } },
                { binding: 2, resource: { buffer: this.activeBinsBuffer } },
                { binding: 3, resource: { buffer: this.renderBinBoundsBuffer } },
                { binding: 4, resource: { buffer: this.hiZPyramidBuffer } },
                { binding: 5, resource: { buffer: this.b6IndirectBuffer } },
                { binding: 6, resource: { buffer: this.survivingBuffer } },
                { binding: 7, resource: { buffer: this.survCountBuffer } },
                { binding: 8, resource: { buffer: this.hiZParamsBuffer } },
                { binding: 10, resource: { buffer: this.binKeepBuffer } },
            ],
        });
        this.binPreCullBindGroup = this.device.createBindGroup({
            layout: this.binPreCullPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.camWaterBuffer } },
                { binding: 2, resource: { buffer: this.activeBinsBuffer } },
                { binding: 3, resource: { buffer: this.renderBinBoundsBuffer } },
                { binding: 5, resource: { buffer: this.b6IndirectBuffer } },
                { binding: 6, resource: { buffer: this.survivingBuffer } },
                { binding: 7, resource: { buffer: this.preSurvCountBuffer } },
                { binding: 9, resource: { buffer: this.cellMassBuffer } },
                { binding: 10, resource: { buffer: this.binKeepBuffer } },
                { binding: 11, resource: { buffer: this.cullParamsBuffer } },
            ],
        });
        // Zero-VRAM aliasing: write VisibleInstance into the stale ping-pong posBufs[idx ^ 1]
        this.prepareBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.prepareBindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.renderUniformBuffer } },
                { binding: 2, resource: { buffer: this.cullParamsBuffer } },
                { binding: 3, resource: { buffer: this.hiZPyramidBuffer } },
                { binding: 4, resource: { buffer: this.posBufs[idx ^ 1] } },
                { binding: 5, resource: { buffer: this.drawArgsBuffer } },
                { binding: 6, resource: { buffer: this.survivingBuffer } },
                { binding: 7, resource: { buffer: this.rectBuffer } },
                { binding: 8, resource: { buffer: this.hiZParamsBuffer } },
                { binding: 9, resource: { buffer: this.camWaterBuffer } },
                { binding: 10, resource: { buffer: this.cellMassBuffer } },
            ],
        }));
    }

    _updateHiZLayout(w, h) {
        const padW = Math.max(64, Math.ceil(w / 64) * 64);
        const padH = Math.max(64, Math.ceil(h / 64) * 64);
        const coarseW = padW >> 2;
        const coarseH = padH >> 2;
        const superW = padW >> 4;
        const superH = padH >> 4;
        const megaW = padW >> 6;
        const megaH = padH >> 6;
        const fmin2W = padW >> 1;
        const fmin2H = padH >> 1;

        const coverCount = padW * padH;
        const offCoarse = coverCount;
        const coarseCount = coarseW * coarseH;
        const offSuper = offCoarse + coarseCount;
        const superCount = superW * superH;
        const offMega = offSuper + superCount;
        const megaCount = megaW * megaH;
        const offFmin2 = offMega + megaCount;
        const totalWords = offFmin2 + fmin2W * fmin2H;
        const totalBytes = totalWords * 4;
        const staticBytes = fmin2W * fmin2H * 4;

        const maxStorage = this.device.limits?.maxStorageBufferBindingSize ?? (128 * 1024 * 1024);
        const maxBuf = this.device.limits?.maxBufferSize ?? maxStorage;
        const limit = Math.min(maxStorage, maxBuf);
        if (totalBytes > limit) {
            throw new Error(`Hi-Z pyramid (${totalBytes} B for ${w}x${h}) exceeds device storage buffer limit (${limit} B).`);
        }

        const p = this.hiZParamsData;
        p[0] = w;
        p[1] = h;
        p[2] = padW;
        p[3] = padH;
        p[4] = coarseW;
        p[5] = coarseH;
        p[6] = superW;
        p[7] = superH;
        p[8] = megaW;
        p[9] = megaH;
        p[10] = offCoarse;
        p[11] = offSuper;
        p[12] = offMega;
        p[13] = (this.hiZGen << 24) >>> 0;
        p[14] = offFmin2;
        p[15] = fmin2W;
        this.device.queue.writeBuffer(this.hiZParamsBuffer, 0, p);

        if (padW !== this.hiZPadW || padH !== this.hiZPadH || !this.hiZPyramidBuffer) {
            this.hiZPyramidBuffer?.destroy();
            this.staticCoverBuffer?.destroy();
            this.hiZPyramidBuffer = this.device.createBuffer({
                label: 'unified hi-z pyramid buffer',
                size: totalBytes,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            this.staticCoverBuffer = this.device.createBuffer({
                label: 'static scene fmin2 cover buffer',
                size: staticBytes,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            this.hiZPadW = padW;
            this.hiZPadH = padH;
            this.hiZMegaW = megaW;
            this.hiZMegaH = megaH;
            this.hiZNeedsClear = true;
            this._rebuildHiZBindGroups();
        }
    }

    allocateTargets(w, h) {
        w = Math.max(1, Math.trunc(w));
        h = Math.max(1, Math.trunc(h));
        if (this.depthTex) {
            this.depthTex.destroy();
            this.cachedColorTex.destroy();
            this.cachedDepthTex.destroy();
        }
        this.texW = w;
        this.texH = h;
        this.sceneCacheValid = false;
        this.cullValid = false;
        this._updateHiZLayout(w, h);
        const transientBit = this.gpuCaps.transientAttachment || 0;

        this.depthTex = this.device.createTexture({
            label: 'particles transient depth buffer',
            size: [w, h, 1],
            format: 'depth32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | transientBit,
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
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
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
        this.bakeStaticCoverBindGroup = this.device.createBindGroup({
            layout: this.bakeStaticCoverPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: this.cachedDepthView },
                { binding: 2, resource: { buffer: this.staticCoverBuffer } },
                { binding: 7, resource: { buffer: this.hiZParamsBuffer } },
            ],
        });
        this.staticDownsampleBindGroup = this.device.createBindGroup({
            layout: this.staticDownsampleLayout,
            entries: [{ binding: 10, resource: this.cachedDepthView }],
        });
        this._rebuildDuckBindGroup();

        this._cachePassDesc.colorAttachments[0].view = this.cachedColorView;
        this._cachePassDesc.depthStencilAttachment.view = this.cachedDepthView;
        this._mainPassDesc.depthStencilAttachment.view = this.depthView;

        if (this.fluidTargetsAllocated || this.renderMode === 'fluid') {
            this.allocateFluidTargets(w, h);
        }
    }

    _bakeThickStaticDepth(commandEncoder) {
        if (!this.fluidTargetsAllocated || !this.staticDownsampleBindGroup) return;
        const dPass = commandEncoder.beginRenderPass(this._downsampleStaticDepthPassDesc);
        dPass.setPipeline(this.downsampleStaticDepthPipeline);
        dPass.setBindGroup(0, this.staticDownsampleBindGroup);
        dPass.draw(3);
        dPass.end();
        this.thickStaticDepthValid = true;
    }

    // Bake cached static scene + staticCoverBuffer BEFORE simulator/cull when camera, slope, or planks changed!
    prepareSceneCache(commandEncoder, sceneDirty = true) {
        if (this.canvas.width !== this.texW || this.canvas.height !== this.texH) {
            this.allocateTargets(this.canvas.width, this.canvas.height);
        }
        if (!this.sceneCacheValid || sceneDirty) {
            const cPass = commandEncoder.beginRenderPass(this._cachePassDesc);
            cPass.setPipeline(this.scenePipeline);
            cPass.setBindGroup(0, this.sceneBindGroup);
            cPass.draw(3);
            cPass.end();

            const bakePass = commandEncoder.beginComputePass();
            bakePass.setPipeline(this.bakeStaticCoverPipeline);
            bakePass.setBindGroup(0, this.bakeStaticCoverBindGroup);
            bakePass.dispatchWorkgroups(Math.ceil((this.hiZPadW >> 1) / 16), Math.ceil((this.hiZPadH >> 1) / 16), 1);
            bakePass.end();

            this.sceneCacheValid = true;
            this.thickStaticDepthValid = false;
        }
        if (this.fluidTargetsAllocated && !this.thickStaticDepthValid) {
            this._bakeThickStaticDepth(commandEncoder);
        }
    }

    // Hoisted into the simulator's single pre-pass blit batch!
    prepareCull(commandEncoder, numParticles) {
        const d = this.cullParamsData;
        const thr = this.shellMassThreshold;
        const en = this.shellCull ? 1 : 0;
        if (numParticles !== this.lastParticleCount || d[1] !== thr || d[2] !== en) {
            d[0] = numParticles;
            d[1] = thr;
            d[2] = en;
            this.device.queue.writeBuffer(this.cullParamsBuffer, 0, d);
            this.lastParticleCount = numParticles;
        }
        if (numParticles > 0) {
            this.hiZGen++;
            if (this.hiZGen > 255 || this.hiZNeedsClear) {
                this.hiZGen = 1;
                this.hiZNeedsClear = false;
                commandEncoder.clearBuffer(this.hiZPyramidBuffer);
            }
            this.hiZParamsData[13] = (this.hiZGen << 24) >>> 0;
            this.device.queue.writeBuffer(this.hiZParamsBuffer, 52, this.hiZParamsData.subarray(13, 14));
            if (!this.sceneCacheValid) {
                commandEncoder.clearBuffer(this.staticCoverBuffer);
            }
            commandEncoder.clearBuffer(this.survCountBuffer, 0, 4);
            commandEncoder.clearBuffer(this.preSurvCountBuffer, 0, 4);
            commandEncoder.clearBuffer(this.drawArgsBuffer, 4, 4);
        }
    }

    appendCamWaterProbe(computePass) {
        if (this.renderMode !== 'fluid') return;
        computePass.setPipeline(this.probeCamWaterPipeline);
        computePass.setBindGroup(0, this.probeCamWaterBindGroup);
        computePass.dispatchWorkgroups(1);
    }

    // Appended directly into the simulator's single mega compute pass (fromSim: bin bounds were just written by g2p_sub1)
    appendCull(computePass, numParticles, posIdx = 0, skipCamProbe = false, fromSim = false, commandEncoder = null, profiler = null) {
        if (numParticles <= 0) return computePass;
        if (fromSim) this.binsValid = true;
        const markGroups = Math.ceil(numParticles / 256);
        if (!skipCamProbe) {
            this.appendCamWaterProbe(computePass);
        }
        // Pre-cull (trusted bins only): frustum + buried-interior bins skip both mark and bin_cull.
        // Its own counter (cleared in prepareCull) feeds surviving, then bin_cull reuses surviving with survCountBuffer.
        const preCull = this.binsValid && this.shellCull;
        if (preCull) {
            if (profiler && commandEncoder) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_pre');
            computePass.setPipeline(this.binPreCullPipeline);
            computePass.setBindGroup(0, this.binPreCullBindGroup);
            computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);
            computePass.setPipeline(this.finalizeSurvivePipeline);
            computePass.setBindGroup(0, this.finalizePreSurviveBindGroup);
            computePass.dispatchWorkgroups(1);
            if (profiler && commandEncoder) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_mark');
            computePass.setPipeline(this.markBinsPipeline);
            computePass.setBindGroup(0, this.markBinsBindGroups[posIdx]);
            computePass.dispatchWorkgroupsIndirect(this.survArgsBuffer, 0);
        } else {
            if (profiler && commandEncoder) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_mark');
            computePass.setPipeline(this.markPipeline);
            computePass.setBindGroup(0, this.markBindGroups[posIdx]);
            computePass.dispatchWorkgroups(Math.min(markGroups, 32768), Math.ceil(markGroups / 32768), 1);
        }
        if (profiler && commandEncoder) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_hiz');
        computePass.setPipeline(this.buildCoarsePipeline);
        computePass.setBindGroup(0, this.buildCoarseBindGroup);
        computePass.dispatchWorkgroups(this.hiZMegaW, this.hiZMegaH, 1);
        // Without trusted bin bounds (only right after a reset) the visible list stays empty this frame
        if (this.binsValid) {
            if (profiler && commandEncoder) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_bin');
            computePass.setPipeline(preCull ? this.binCullKeptPipeline : this.binCullPipeline);
            computePass.setBindGroup(0, preCull ? this.binCullKeptBindGroup : this.binCullBindGroup);
            computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);
            computePass.setPipeline(this.finalizeSurvivePipeline);
            computePass.setBindGroup(0, this.finalizeSurviveBindGroup);
            computePass.dispatchWorkgroups(1);
            if (profiler && commandEncoder) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_prepare');
            computePass.setPipeline(this.renderMode === 'fluid' ? this.prepareFluidPipeline : this.prepareParticlesPipeline);
            computePass.setBindGroup(0, this.prepareBindGroups[posIdx]);
            computePass.dispatchWorkgroupsIndirect(this.survArgsBuffer, 0);
        }
        if (this.renderMode === 'fluid') {
            computePass.setPipeline(this.finalizeThickPipeline);
            computePass.setBindGroup(0, this.finalizeThickBindGroup);
            computePass.dispatchWorkgroups(1);
        }
        this.lastCullPosIdx = posIdx;
        this.cullValid = true;
        return computePass;
    }

    // Standalone cull pass used only when paused and camera/canvas changed
    executeCullStandalone(commandEncoder, numParticles, posIdx = 0) {
        if (numParticles <= 0) return;
        this.prepareCull(commandEncoder, numParticles);
        const pass = commandEncoder.beginComputePass();
        this.appendCull(pass, numParticles, posIdx);
        pass.end();
    }

    executeRender(context, commandEncoder, numParticles, duckCount = 0, sceneDirty = true, profiler = null) {
        if (this.canvas.width !== this.texW || this.canvas.height !== this.texH) {
            this.allocateTargets(this.canvas.width, this.canvas.height);
        }

        // Fallback if caller did not invoke prepareSceneCache before simulator.execute
        if (!this.sceneCacheValid || sceneDirty) {
            this.prepareSceneCache(commandEncoder, sceneDirty);
        }

        // --- Photorealistic Fluid Render Mode (SSFR) ---
        if (this.renderMode === 'fluid' && numParticles > 0) {
            if (!this.fluidTargetsAllocated) {
                this.allocateFluidTargets(this.texW, this.texH);
            }
            if (!this.thickStaticDepthValid) {
                this._bakeThickStaticDepth(commandEncoder);
            }
            const visBuf = this.posBufs[this.lastCullPosIdx ^ 1];

            const bgIdx = duckCount > 0 ? 1 : 0;

            // 1A. Offscreen BG + Ducks pass (skipped completely when duckCount === 0)
            if (duckCount > 0) {
                const bgPass = commandEncoder.beginRenderPass(
                    profiler ? profiler.withRenderTimestamps(this._bgDucksPassDesc, 'render_bgDucks') : this._bgDucksPassDesc
                );
                bgPass.setPipeline(this.blitPipeline);
                bgPass.setBindGroup(0, this.blitBindGroup);
                bgPass.draw(3);
                bgPass.setPipeline(this.duckPipeline);
                bgPass.setBindGroup(0, this.duckBindGroup);
                bgPass.draw(36, duckCount);
                bgPass.end();
            }

            // 1B. Minimal-MRT 5 B/px Fluid Surface Depth + Speed Splat (r8unorm + depth32float)
            const activeBgDepthTex = bgIdx ? this.bgDepthZTex : this.cachedDepthTex;
            if (this.depthCopy) {
                commandEncoder.copyTextureToTexture(
                    { texture: activeBgDepthTex, aspect: 'all' },
                    { texture: this.fluidZTex, aspect: 'all' },
                    { width: this.texW, height: this.texH, depthOrArrayLayers: 1 },
                );
            }
            const fluidDepthPassDesc = this.depthCopy ? this._fluidDepthPassDescLoad : this._fluidDepthPassDescClear;
            const depthPass = commandEncoder.beginRenderPass(
                profiler ? profiler.withRenderTimestamps(fluidDepthPassDesc, 'render_fluidDepth') : fluidDepthPassDesc
            );
            depthPass.setPipeline(this.fluidDepthPipeline);
            depthPass.setBindGroup(0, this.ssfrSplatBindGroups[this.lastCullPosIdx]);
            depthPass.setVertexBuffer(0, visBuf);
            depthPass.drawIndirect(this.drawArgsBuffer, 0);
            depthPass.end();

            // 2. Quarter-Res Additive Thickness Splat w/ conservative static Early-Z (strided records, 0 underwater)
            const thickPass = commandEncoder.beginRenderPass(
                profiler ? profiler.withRenderTimestamps(this._fluidThickPassDesc, 'render_thick') : this._fluidThickPassDesc
            );
            thickPass.setPipeline(this.fluidThickPipeline);
            thickPass.setBindGroup(0, this.ssfrSplatBindGroups[this.lastCullPosIdx]);
            thickPass.setVertexBuffer(0, visBuf);
            thickPass.drawIndirect(this.thickArgsBuffer, 0);
            thickPass.end();

            // 3. Single-Pass Tiled Compute Narrow-Range Filter (classify -> H2 -> V2 -> fused H1+V1 when !fastSmooth)
            commandEncoder.clearBuffer(this.smoothTileIndirectBuf, 0, 4);
            let sPass = profiler
                ? profiler.beginCompute(commandEncoder, profiler.splitPasses ? 'render_smooth_classify' : 'render_smooth')
                : commandEncoder.beginComputePass();
            sPass.setPipeline(this.smoothClassifyPipeline);
            sPass.setBindGroup(0, this.smoothClassifyBG[bgIdx]);
            sPass.dispatchWorkgroups(this.smoothTilesX, this.smoothTilesY, 1);

            sPass.setPipeline(this.smoothFinalizePipeline);
            sPass.setBindGroup(0, this.smoothFinalizeBG);
            sPass.dispatchWorkgroups(1, 1, 1);

            if (profiler) sPass = profiler.nextCompute(commandEncoder, sPass, 'render_smooth_h2');
            sPass.setPipeline(this.smoothH2Pipeline);
            sPass.setBindGroup(0, this.smoothH2BG[bgIdx]);
            sPass.dispatchWorkgroupsIndirect(this.smoothTileIndirectBuf, 0);

            if (profiler) sPass = profiler.nextCompute(commandEncoder, sPass, 'render_smooth_v2');
            sPass.setPipeline(this.smoothV2Pipeline);
            sPass.setBindGroup(0, this.smoothV2BG);
            sPass.dispatchWorkgroupsIndirect(this.smoothTileIndirectBuf, 0);

            if (!this.fastSmooth) {
                if (profiler) sPass = profiler.nextCompute(commandEncoder, sPass, 'render_smooth_hv1');
                sPass.setPipeline(this.smoothHV1Pipeline);
                sPass.setBindGroup(0, this.smoothHV1BG);
                sPass.dispatchWorkgroupsIndirect(this.smoothTileIndirectBuf, 0);
            }
            sPass.end();

            // 4. Late swapchain acquisition + Final Photorealistic Water Composite
            const swapView = context.getCurrentTexture().createView();
            this._compositePassDesc.colorAttachments[0].view = swapView;
            const compPass = commandEncoder.beginRenderPass(
                profiler ? profiler.withRenderTimestamps(this._compositePassDesc, 'render_composite') : this._compositePassDesc
            );
            compPass.setPipeline(this.fluidCompositePipeline);
            compPass.setBindGroup(0, (this.fastSmooth ? this.ssfrCompositeBindGroupFast : this.ssfrCompositeBindGroupFull)[bgIdx]);
            compPass.draw(3);
            compPass.end();
            return;
        }

        // --- Fast Single-Pass Particles Render Mode ---
        const swapView = context.getCurrentTexture().createView();
        this._mainPassDesc.colorAttachments[0].view = swapView;
        const pass = commandEncoder.beginRenderPass(
            profiler ? profiler.withRenderTimestamps(this._mainPassDesc, 'render_particles') : this._mainPassDesc
        );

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
            pass.setBindGroup(0, this.sphereBindGroups[this.lastCullPosIdx]);
            pass.setVertexBuffer(0, this.posBufs[this.lastCullPosIdx ^ 1]);
            pass.setVertexBuffer(1, this.rectBuffer);
            pass.drawIndirect(this.drawArgsBuffer, 0);
        }

        pass.end();
    }
}
