// High-performance Dual-Mode Renderer (Particles Mode + Photorealistic SSFR Fluid Mode):
// 1. Dynamic W x H pixel-center exact 6-level Hi-Z pyramid buffer (padW x padH: cover -> coarse -> super -> mega + coarse_fmin + fmin2)
//    seeded from static cachedDepthTex, push-down/pull-up build, exact row-slab B6 bin cull -> indirect sub-chunk prepare
//    with fmin2 fast reject and per-splat open-pixel quad rects, live cell_mass submergence probe
// 2. Cached raymarched static scene pre-pass (runs ONLY when camera, slope, or wood planks change!)
// 3. Particles Mode: Single TBDR-friendly render pass with optional shader-f16 flat varyings (32B vs 52B)
// 4. Fluid Mode: Optional BG+Ducks pass (skipped when 0 ducks) -> 5 B/px Fluid Depth+Speed pass (r8 + depth32f) ->
//                GPU-Driven strided Thickness w/ quarter-res Early-Z -> Tiled Compute Narrow-Range Filter -> f16/f32 Water Composite

// brick_mass cells are scaled by fp * particleMass in p2g_1, so rest-density water is REST_DENSITY * fp per cell
// at every particle count (mirrors mls-mpm.js restDensity)
const REST_DENSITY = 4.0;
const SHELL_DENSITY_FRAC = 0.85;

const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);
function f32ToF16Bits(x) {
    if (!(x > 0)) return 0;
    _f32[0] = x;
    const u = _u32[0];
    const e = ((u >>> 23) & 0xff) - 112;
    if (e >= 31) return 0x7bff;
    if (e <= 0) return Math.round(((u & 0x7fffff) | 0x800000) * Math.pow(2, e - 14));
    const r = (e << 10) | ((u >>> 13) & 0x3ff);
    const rem = u & 0x1fff;
    return Math.min(0x7bff, r + (rem > 0x1000 || (rem === 0x1000 && (r & 1)) ? 1 : 0));
}

export class FluidRenderer {
    constructor(
        device, canvas, presentationFormat,
        radius, fov, posBufs,
        renderUniformBuffer, blockBuffer, duckBuffer, gpuCaps = null,
        cellMassBuffer = null, boxX = 228, boxY = 246, boxZ = 318, bins = null, opts = null
    ) {
        this.device = device;
        this.alpine = !!opts?.alpine;
        this.highQuality = !!opts?.highQuality;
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
        this.clearColor = { r: 0.10, g: 0.15, b: 0.22, a: 1.0 };
        this.lastParticleCount = -1;
        this.lastCullPosIdx = 0;
        this.cullParamsData = new Uint32Array(4);
        this.hiZParamsData = new Uint32Array(16);
        this.hiZGenView = this.hiZParamsData.subarray(13, 14);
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
        this.bgCacheValid = false;
        this.prevDuckCount = 0;
        this.prevDuckBuffer = null;
        this.cullValid = false;
        this.renderMode = 'particles';
        this.fluidTargetsAllocated = false;
        this.thickStaticDepthValid = false;
        this._smoothIndirectCleared = false;
        this.fastSmooth = false;
        this.depthCopy = !!opts?.depthCopy;
        this.packedPositions = opts?.packedPositions !== false;
        this.shellCull = opts?.shellCull !== false;
        this.fastCaustics = opts?.fastCaustics !== false;
        this.thickStrideOpt = this.highQuality ? 1 : [1, 2, 4, 8].includes(opts?.thickStride) ? opts.thickStride : 0;
        this.visIdx = 0;
        this.visMarkIdx = 0;
        this.visValid = false;
        this.visFrame = 0;
        this.visCarryActive = false;
        this.visBitsBufs = null;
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

    async initialize() {
        const v = '20261220';
        const [sceneSdf, sceneWgsl, duckWgsl, sphere, spherePrepare, hiZBuild, ssfrWgsl, ssfrSmoothWgsl, binCull, drops] = await Promise.all([
            fetch(`mls-mpm/sceneSdf.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/scene.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/duck.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/sphere.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/spherePrepare.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/hiZBuild.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/ssfr.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/ssfrSmooth.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/binCull.wgsl?v=${v}`).then(r => r.text()),
            fetch(`render/drop.wgsl?v=${v}`).then(r => r.text()),
        ]);

        let landscape = '', water = '', environment = '';
        const envLayout = [];
        this.envEntries = [];
        if (this.alpine) {
            const [sky, terrain, surge, bitmap] = await Promise.all([
                fetch('render/environment.wgsl').then(r => r.text()),
                fetch('render/alpine.wgsl').then(r => r.text()),
                fetch('render/surge.wgsl').then(r => r.text()),
                fetch('media/alpine_env.jpg').then(r => r.blob()).then(blob => createImageBitmap(blob)),
            ]);
            environment = sky;
            landscape = terrain;
            water = surge;
            const size = [bitmap.width, bitmap.height];
            const env = this.device.createTexture({
                size, format: 'rgba8unorm-srgb',
                usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
            });
            this.device.queue.copyExternalImageToTexture({ source: bitmap }, { texture: env }, size);
            bitmap.close();
            envLayout.push(
                { binding: 15, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
                { binding: 16, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
            );
            this.envEntries.push(
                { binding: 15, resource: env.createView() },
                { binding: 16, resource: this.device.createSampler({ addressModeU: 'repeat', magFilter: 'linear', minFilter: 'linear' }) },
            );
        }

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

        const sceneModule = this.device.createShaderModule({ label: 'scene', code: `const ALPINE = ${this.alpine};\n` + sceneSdf + '\n' + sceneWgsl + environment + landscape });
        const duckModule = this.device.createShaderModule({ label: 'duck', code: duckWgsl });
        const sphereModule = this.device.createShaderModule({ label: 'sphere', code: sphereCode + drops });
        const hiZBuildModule = this.device.createShaderModule({ label: 'hiZBuild', code: hiZBuild });
        const ssfrModule = this.device.createShaderModule({ label: 'ssfr', code: ssfrCode + environment + water + (this.alpine ? drops : '') });
        const ssfrSmoothModule = this.device.createShaderModule({ label: 'ssfrSmooth', code: ssfrSmoothWgsl });
        let smoothClassifyOptPipe = null;
        let smoothH2OptPipe = null;
        let smoothV2OptPipe = null;
        if (this.gpuCaps.subgroupsScan256 && (this.gpuCaps.sgMin ?? 0) >= 32) {
            const blockReAll = (name) => new RegExp(`/\\*${name}\\*/[\\s\\S]*?/\\*END_${name}\\*/`, 'g');
            const sgSmoothCode = 'enable subgroups;\nrequires subgroup_id;\n' + ssfrSmoothWgsl
                .replace(
                    `    @builtin(local_invocation_index) lid: u32,\n) {`,
                    `    @builtin(subgroup_id) sg_id: u32,\n    @builtin(subgroup_invocation_id) sg_lid: u32,\n    @builtin(subgroup_size) sg_size: u32,\n) {\n    let lid = sg_id * sg_size + sg_lid;`
                )
                .replace(
                    `    @builtin(local_invocation_index) lid: u32,\n) {`,
                    `    @builtin(subgroup_id) sg_id: u32,\n    @builtin(subgroup_invocation_id) sg_lid: u32,\n    @builtin(subgroup_size) sg_size: u32,\n) {\n    let lid = sg_id * sg_size + sg_lid;`
                )
                .replace(blockRe('CLASSIFY_MAX_BODY'), `let hw_sg = subgroupMax(max_hw);
    if (subgroupElect() && hw_sg > 0.0) {
        let hw_u = bitcast<u32>(hw_sg);
        if (hw_u > atomicLoad(&wg_max_stride)) {
            atomicMax(&wg_max_stride, hw_u);
        }
    }`)
                .replace(blockRe('SMOOTH_PACK_DECL'), '')
                .replace(blockReAll('SMOOTH_PACK_BODY'), `let p = select(0u, 0x10000u | u32(round(clamp(out_s, 0.0, 1.0) * 255.0)), in_bounds && out_d <= 9e4);
    let h = p + subgroupShuffleDown(p, 1u);
    let q2x2 = h + subgroupShuffleDown(h, 16u);
    let cnt = q2x2 >> 16u;
    let v = select(0u, ((q2x2 & 0xFFFFu) + (cnt >> 1u)) / cnt, cnt > 0u);
    let b1 = subgroupShuffleDown(v, 2u);
    let b2 = subgroupShuffleDown(v, 4u);
    let b3 = subgroupShuffleDown(v, 6u);
    if ((lx & 7u) == 0u && (ly & 1u) == 0u && in_bounds) {
        speed_out[(u32(py) >> 1u) * params.speed_row_words + (u32(px) >> 3u)] = v | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }`);
            this.device.pushErrorScope('validation');
            try {
                const mod = this.device.createShaderModule({ label: 'ssfrSmooth_sg', code: sgSmoothCode });
                const [cCls, cH2, cV2] = await Promise.all([
                    this.device.createComputePipelineAsync({
                        label: 'ssfr classify_tiles sg pipeline',
                        layout: 'auto',
                        compute: { module: mod, entryPoint: 'classify_tiles' },
                    }),
                    this.device.createComputePipelineAsync({
                        label: 'ssfr smooth_h2 sg pipeline',
                        layout: 'auto',
                        compute: { module: mod, entryPoint: 'smooth_h2' },
                    }),
                    this.device.createComputePipelineAsync({
                        label: 'ssfr smooth_v2 sg pipeline',
                        layout: 'auto',
                        compute: { module: mod, entryPoint: 'smooth_v2' },
                    }),
                ]);
                const err = await this.device.popErrorScope();
                if (!err) {
                    smoothClassifyOptPipe = cCls;
                    smoothH2OptPipe = cH2;
                    smoothV2OptPipe = cV2;
                } else {
                    console.warn('ssfrSmooth sg fallback:', err.message);
                }
            } catch (e) {
                await this.device.popErrorScope().catch(() => {});
                console.warn('ssfrSmooth sg fallback:', e);
            }
        }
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
        this.visIdx = 0;
        this.visMarkIdx = 0;
        this.visValid = false;
        this.depthBuckets = this.device.features.has('indirect-first-instance') ? 16 : 1;
        const maxSurvChunks = 1 + Math.floor(this.particleCapacity / 256) + this.maxActiveBins;
        this.survivingBuffer = this.device.createBuffer({
            label: 'surviving bin sub-chunks buffer',
            size: 8 * maxSurvChunks,
            usage: GPUBufferUsage.STORAGE,
        });
        this.bucketCountsBuffer = this.device.createBuffer({
            label: 'depth-bucket counts buffer',
            size: 8 * this.depthBuckets,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.survSortedBuffer = this.device.createBuffer({
            label: 'depth-bucketed surviving sub-chunks buffer',
            size: 8 * maxSurvChunks,
            usage: GPUBufferUsage.STORAGE,
        });
        this.bucketArgsBuffer = this.device.createBuffer({
            label: 'depth-bucket drawIndirect buffer',
            size: 16 * this.depthBuckets,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        {
            const initArgs = new Uint32Array(4 * this.depthBuckets);
            for (let b = 0; b < this.depthBuckets; b++) initArgs[b * 4] = 4;
            this.device.queue.writeBuffer(this.bucketArgsBuffer, 0, initArgs);
        }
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
        this.visBitsBufs = this._createVisBitsBuffers();
        this.survArgsBuffer = this.device.createBuffer({
            label: 'prepare 2D dispatch args',
            size: 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        this.candCountBuffer = this.device.createBuffer({
            label: 'coarse survivor counter',
            size: 4,
            usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.candArgsBuffer = this.device.createBuffer({
            label: 'coarse survivor 2D dispatch args + fallback args',
            size: 32,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        this.thickArgsBuffer = this.device.createBuffer({
            label: 'thickness drawIndirect buffer',
            size: 16 * this.depthBuckets,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        {
            const initThick = new Uint32Array(4 * this.depthBuckets);
            for (let b = 0; b < this.depthBuckets; b++) initThick[b * 4] = 4;
            this.device.queue.writeBuffer(this.thickArgsBuffer, 0, initThick);
        }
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
        this.smoothCompArgsBuf = this.device.createBuffer({
            label: 'ssfr composite draw indirect args',
            size: 48,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.smoothCompArgsBuf, 0, new Uint32Array([3, 1, 0, 0, 4, 0, 0, 0, 3, 0, 0, 0]));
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
                ...envLayout,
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
        const duckRestoreLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
                { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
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
        this.nearestSampler = this.device.createSampler({
            magFilter: 'nearest',
            minFilter: 'nearest',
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
                ...(this.alpine ? [{ binding: 17, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }] : []),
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
                ...envLayout,
                ...(this.alpine ? [{ binding: 17, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } }] : []),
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
                { binding: 12, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 14, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
            ],
        });
        this.bgCopyLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
            ],
        });

        const blitPipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [blitLayout] });
        const duckPipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [duckLayout] });
        const duckRestorePipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [duckRestoreLayout] });
        const ssfrSplatPipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.ssfrSplatLayout] });
        const ssfrCompositePipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.ssfrCompositeLayout] });
        const bgCopyPipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.bgCopyLayout] });

        const boxConstants = {
            box_x: this.boxX,
            box_y: this.boxY,
            box_z: this.boxZ,
            blocks_y: Math.ceil(this.boxY / 8),
            blocks_z: Math.ceil(this.boxZ / 8),
        };
        const probeConstants = {
            ...boxConstants,
            inv_rest_mass_fp: 1.0 / REST_DENSITY,
        };
        const submergeConstants = {
            ...boxConstants,
            submerge_thr: f32ToF16Bits(0.9),
            submerge_center_thr: f32ToF16Bits(1.4),
        };

        // Explicit shared layout across specialized fluid & particles prepare pipelines (bindings 0..10)
        this.prepareBindGroupLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 10, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 11, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 12, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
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
        let prepareCoarseFluidPipe = null;
        let prepareFineFluidPipe = null;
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
            const useBallot32 = (this.gpuCaps.sgMin ?? 0) === 32 && (this.gpuCaps.sgMax ?? 0) === 32;
            const sgBuiltin = useBallot32 ? '@builtin(subgroup_invocation_id) sg_lid: u32,' : '';
            const sgBody = useBallot32 ? `
    let m = subgroupBallot(is_visible).x;
    let sg_cnt = countOneBits(m);
    let sg_rank = countOneBits(m & ((1u << sg_lid) - 1u));
    let sg_lin = subgroupAll((lid & 31u) == sg_lid);
    let is_elect = subgroupElect();
    var sg_base = 0u;
    if (sg_lin) {
        if (sg_lid == 0u && sg_cnt > 0u) {
            let base_pid = vis_base_pid + (lid & ~31u);
            let w0 = base_pid >> 5u;
            let sh = base_pid & 31u;
            if (sh == 0u) {
                if (base_pid + 31u < vis_end_pid) {
                    atomicStore(&vis_bits[w0], m);
                } else {
                    atomicOr(&vis_bits[w0], m);
                }
            } else {
                let lo = m << sh;
                let hi = m >> (32u - sh);
                if (lo != 0u) { atomicOr(&vis_bits[w0], lo); }
                if (hi != 0u) { atomicOr(&vis_bits[w0 + 1u], hi); }
            }
            sg_base = atomicAdd(&bucket_args[bucket * 4u + 1u], sg_cnt) + atomicLoad(&bucket_args[bucket * 4u + 3u]);
        }
    } else {
        if (is_visible) { atomicOr(&vis_bits[vis_pid >> 5u], 1u << (vis_pid & 31u)); }
        if (is_elect && sg_cnt > 0u) {
            sg_base = atomicAdd(&bucket_args[bucket * 4u + 1u], sg_cnt) + atomicLoad(&bucket_args[bucket * 4u + 3u]);
        }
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
    }` : `
    let flag = select(0u, 1u, is_visible);
    let sg_rank = subgroupExclusiveAdd(flag);
    let sg_cnt = subgroupAdd(flag);
    let v_word = vis_pid >> 5u;
    let v_bit = 1u << (vis_pid & 31u);
    let vw0 = subgroupMin(select(0xFFFFFFFFu, v_word, is_visible));
    let vm0 = is_visible && (v_word == vw0);
    let vo0 = subgroupOr(select(0u, v_bit, vm0));
    let vrem = is_visible && !vm0;
    let vw1 = subgroupMin(select(0xFFFFFFFFu, v_word, vrem));
    let vm1 = vrem && (v_word == vw1);
    let vo1 = subgroupOr(select(0u, v_bit, vm1));
    var sg_base = 0u;
    if (subgroupElect() && sg_cnt > 0u) {
        if (vw0 != 0xFFFFFFFFu) { atomicOr(&vis_bits[vw0], vo0); }
        if (vw1 != 0xFFFFFFFFu) { atomicOr(&vis_bits[vw1], vo1); }
        sg_base = atomicAdd(&bucket_args[bucket * 4u + 1u], sg_cnt) + atomicLoad(&bucket_args[bucket * 4u + 3u]);
    }
    if (vrem && !vm1) {
        atomicOr(&vis_bits[v_word], v_bit);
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
                .replace(blockRe('PREP_BUILTIN'), sgBuiltin)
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
            if (useBallot32 && this.packedPositions) {
                const splitCode = `enable subgroups;
override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;
override submerge_thr: u32 = 0x3B33u;
override submerge_center_thr: u32 = 0x3D9Au;
struct BrickVelF16 { map: array<u32, 35964>, cells: array<vec2<u32>>, }
struct RenderUniforms { texel_size: vec2f, sphere_size: f32, half_size: f32, inv_projection_matrix: mat4x4f, projection_matrix: mat4x4f, view_matrix: mat4x4f, inv_view_matrix: mat4x4f, box_size: vec3f, render_z_offset: f32, box_anchor_z: f32, scene_id: u32, fluid_style: u32, sim_time: f32, absorption: vec4f, fluid_params: vec4f, }
struct VisibleInstance { pid: u32, packed_color_rim: u32, }
struct CullParams { particle_count: u32, pad0: u32, pad1: u32, pad2: u32, }
struct HiZParams { w: u32, h: u32, pad_w: u32, pad_h: u32, coarse_w: u32, coarse_h: u32, super_w: u32, super_h: u32, mega_w: u32, mega_h: u32, off_coarse: u32, off_super: u32, off_mega: u32, gen_base: u32, off_fmin2: u32, fmin2_w: u32, }
const RECT_PAD_PX: f32 = 0.0625;
@group(0) @binding(0) var<storage, read> particles: array<vec2<u32>>;
@group(0) @binding(1) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(2) var<uniform> cull_params: CullParams;
@group(0) @binding(3) var<storage, read> hiz: array<u32>;
@group(0) @binding(4) var<storage, read_write> visible: array<VisibleInstance>;
@group(0) @binding(6) var<storage, read> surviving: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> cand_data: array<vec4<u32>>;
@group(0) @binding(8) var<uniform> hiz_params: HiZParams;
@group(0) @binding(9) var<uniform> cam_water: vec4f;
@group(0) @binding(10) var<storage, read> brick_vel_f16: BrickVelF16;
@group(0) @binding(11) var<storage, read_write> vis_bits: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> cand_count: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read_write> bucket_args: array<atomic<u32>>;
fn unpackPos(p: vec2<u32>) -> vec3f { return vec3f(vec3<u32>(p.x & 0x3FFFFu, (p.x >> 18u) | ((p.y & 15u) << 14u), (p.y >> 4u) & 0x7FFFFu)) * (1.0 / 1024.0); }
fn depth_key(dist: f32) -> u32 { return hiz_params.gen_base | (((0x7f800000u - bitcast<u32>(dist)) + 127u) >> 7u); }
fn load_mass(gx: i32, gy: i32, gz: i32) -> u32 {
    let bi = ((u32(gx) >> 3u) * blocks_y + (u32(gy) >> 3u)) * blocks_z + (u32(gz) >> 3u);
    let s1 = brick_vel_f16.map[bi];
    if (s1 == 0u) { return 0u; }
    return brick_vel_f16.cells[((s1 - 1u) << 9u) | ((u32(gx) & 7u) << 6u) | ((u32(gy) & 7u) << 3u) | (u32(gz) & 7u)].y >> 16u;
}
fn is_submerged_interior(pos_sim: vec3f) -> bool {
    let gc = vec3i(floor(pos_sim));
    if (gc.x < 1 || gc.x >= box_x - 1 || gc.y < 1 || gc.y >= box_y - 1 || gc.z < 1 || gc.z >= box_z - 1) { return false; }
    let thr = submerge_thr;
    return load_mass(gc.x, gc.y, gc.z) >= submerge_center_thr && load_mass(gc.x, gc.y + 1, gc.z) >= thr
        && load_mass(gc.x, gc.y, gc.z + 1) >= thr && load_mass(gc.x, gc.y, gc.z - 1) >= thr
        && load_mass(gc.x + 1, gc.y, gc.z) >= thr && load_mass(gc.x - 1, gc.y, gc.z) >= thr;
}
@compute @workgroup_size(256)
fn prepare_coarse(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid_v: vec3<u32>, @builtin(subgroup_invocation_id) sg_lid: u32) {
    let lid = lid_v.x;
    let n_chunks = surviving[0].x;
    let chunk_lin = wg.x + wg.y * 32768u;
    var keep = false;
    var packed = vec4<u32>(0u);
    let use_packed_fine = (cull_params.particle_count <= 0x00FFFFFFu) && (hiz_params.w <= 4096u) && (hiz_params.h <= 4096u);
    if (chunk_lin < n_chunks) {
        let raw_span = surviving[1u + chunk_lin];
        let bucket = raw_span.y >> 27u;
        let span_y = raw_span.y & 0x07FFFFFFu;
        let pid = raw_span.x + lid;
        if (lid < (span_y - raw_span.x) && pid < cull_params.particle_count) {
            let base_r = uniforms.half_size;
            let radius = select(max(0.45, base_r * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
            let submerge = smoothstep(0.26, 0.52, cam_water.x);
            let near_cull = mix(0.5, 2.8, submerge);
            let fx = uniforms.projection_matrix[0][0];
            let fy = uniforms.projection_matrix[1][1];
            let wf = f32(hiz_params.w);
            let hf = f32(hiz_params.h);
            let raw = particles[pid];
            let pos_sim = unpackPos(raw);
            let spd8 = min(raw.y >> 23u, 255u);
            let vp = (uniforms.view_matrix * vec4f(pos_sim + vec3f(0.0, 0.0, uniforms.render_z_offset), 1.0)).xyz;
            let d = -vp.z;
            if (d > near_cull && d - radius <= 50000.0) {
                let inv_d = 1.0 / d;
                let nx = fx * vp.x * inv_d;
                let ny = fy * vp.y * inv_d;
                let rx = abs(fx) * radius * inv_d;
                let ry = abs(fy) * radius * inv_d;
                if (nx + rx >= -1.0 && nx - rx <= 1.0 && ny + ry >= -1.0 && ny - ry <= 1.0 && !(submerge > 0.35 && is_submerged_interior(pos_sim))) {
                    keep = true;
                    if (!use_packed_fine) {
                        packed = vec4<u32>(pid | (bucket << 28u), spd8, 0u, 0u);
                    } else if (d <= radius + 0.2) {
                        packed = vec4<u32>(pid | (bucket << 25u), spd8, 0u, 0u);
                    } else {
                        let cx = (nx * 0.5 + 0.5) * wf;
                        let cy = (ny * 0.5 + 0.5) * hf;
                        let rx_px = rx * wf * 0.5;
                        let ry_px = ry * hf * 0.5;
                        var px0 = max(0, i32(ceil(cx - rx_px - 0.52)));
                        var px1 = min(i32(hiz_params.w) - 1, i32(floor(cx + rx_px - 0.48)));
                        var py0 = max(0, i32(ceil(cy - ry_px - 0.52)));
                        var py1 = min(i32(hiz_params.h) - 1, i32(floor(cy + ry_px - 0.48)));
                        if (px0 > px1 || py0 > py1) {
                            keep = false;
                        } else {
                            let front_key = depth_key(max(0.01, (d - 0.01) - radius));
                            let cx0 = u32(px0) >> 2u;
                            let cx1 = u32(px1) >> 2u;
                            let cy0 = u32(py0) >> 2u;
                            let cy1 = u32(py1) >> 2u;
                            let sx0 = cx0 >> 2u;
                            let sx1 = cx1 >> 2u;
                            let sy0 = cy0 >> 2u;
                            let sy1 = cy1 >> 2u;
                            var occ = false;
                            if ((sx1 - sx0) >= 2u || (sy1 - sy0) >= 2u) {
                                let m_off = hiz_params.off_mega;
                                let mw = hiz_params.mega_w;
                                occ = true;
                                for (var my = sy0 >> 2u; my <= (sy1 >> 2u); my++) {
                                    let mrow = m_off + my * mw;
                                    for (var mx = sx0 >> 2u; mx <= (sx1 >> 2u); mx++) {
                                        if (hiz[mrow + mx] <= front_key) { occ = false; break; }
                                    }
                                    if (!occ) { break; }
                                }
                            }
                            if (!occ && (sx1 - sx0) <= 1u && (sy1 - sy0) <= 1u) {
                                let srow0 = hiz_params.off_super + sy0 * hiz_params.super_w;
                                if (sx0 == sx1 && sy0 == sy1) {
                                    occ = hiz[srow0 + sx0] > front_key;
                                } else {
                                    let srow1 = srow0 + select(0u, hiz_params.super_w, sy1 != sy0);
                                    occ = !(hiz[srow0 + sx0] <= front_key || ((sx1 != sx0) && hiz[srow0 + sx1] <= front_key) || ((sy1 != sy0) && hiz[srow1 + sx0] <= front_key) || ((sx1 != sx0 && sy1 != sy0) && hiz[srow1 + sx1] <= front_key));
                                }
                            } else if (!occ && (sx1 - sx0) <= 8u && (sy1 - sy0) <= 8u) {
                                let sw = hiz_params.super_w;
                                occ = true;
                                for (var sy = sy0; sy <= sy1; sy++) {
                                    let srow = hiz_params.off_super + sy * sw;
                                    for (var sx = sx0; sx <= sx1; sx++) {
                                        if (hiz[srow + sx] <= front_key) { occ = false; break; }
                                    }
                                    if (!occ) { break; }
                                }
                            }
                            if (!occ) {
                                let dx_c = cx1 - cx0;
                                let dy_c = cy1 - cy0;
                                let cw = hiz_params.coarse_w;
                                let c_off = hiz_params.off_coarse;
                                if (dx_c == 0u && dy_c == 0u) {
                                    occ = hiz[c_off + cy0 * cw + cx0] > front_key;
                                } else if (dx_c <= 1u && dy_c <= 1u) {
                                    let r0 = c_off + cy0 * cw;
                                    let r1 = r0 + select(0u, cw, dy_c != 0u);
                                    let o00 = hiz[r0 + cx0] <= front_key;
                                    let o10 = (dx_c != 0u) && hiz[r0 + cx1] <= front_key;
                                    let o01 = (dy_c != 0u) && hiz[r1 + cx0] <= front_key;
                                    let o11 = (dx_c != 0u && dy_c != 0u) && hiz[r1 + cx1] <= front_key;
                                    if (!(o00 || o10 || o01 || o11)) {
                                        occ = true;
                                    } else {
                                        px0 = max(px0, i32(select(cx1, cx0, o00 || o01) << 2u));
                                        px1 = min(px1, i32((select(cx0, cx1, o10 || o11) << 2u) + 3u));
                                        py0 = max(py0, i32(select(cy1, cy0, o00 || o10) << 2u));
                                        py1 = min(py1, i32((select(cy0, cy1, o01 || o11) << 2u) + 3u));
                                    }
                                } else if (dx_c <= 8u && dy_c <= 8u) {
                                    occ = true;
                                    for (var cy_i = cy0; cy_i <= cy1; cy_i++) {
                                        let crow = c_off + cy_i * cw;
                                        for (var cx_i = cx0; cx_i <= cx1; cx_i++) {
                                            if (hiz[crow + cx_i] <= front_key) { occ = false; break; }
                                        }
                                        if (!occ) { break; }
                                    }
                                }
                            }
                            if (occ || px0 > px1 || py0 > py1) {
                                keep = false;
                            } else if ((px1 - px0) <= 24 && (py1 - py0) <= 24 && rx_px <= 14.0 && ry_px <= 14.0) {
                                let dw = u32(px1 - px0);
                                let dh = u32(py1 - py0);
                                let cx_q15 = u32(clamp(floor((cx - f32(px0) + 16.0) * 1024.0 + 0.5), 0.0, 32767.0));
                                let cy_q15 = u32(clamp(floor((cy - f32(py0) + 16.0) * 1024.0 + 0.5), 0.0, 32767.0));
                                let d_u24 = (bitcast<u32>(d) >> 7u) & 0x00FFFFFFu;
                                packed = vec4<u32>(
                                    pid | 0x01000000u | (bucket << 25u),
                                    u32(px0) | (u32(py0) << 12u) | (dw << 24u) | ((dh & 7u) << 29u),
                                    d_u24 | (spd8 << 24u),
                                    cx_q15 | (cy_q15 << 15u) | ((dh >> 3u) << 30u),
                                );
                            } else {
                                packed = vec4<u32>(pid | (bucket << 25u), spd8, 0u, 0u);
                            }
                        }
                    }
                }
            }
        }
    }
    let m = subgroupBallot(keep).x;
    let sg_cnt = countOneBits(m);
    let sg_rank = countOneBits(m & ((1u << sg_lid) - 1u));
    let is_elect = subgroupElect();
    var sg_base = 0u;
    if (is_elect && sg_cnt > 0u) {
        sg_base = atomicAdd(&cand_count[0], sg_cnt);
    }
    let base = subgroupBroadcastFirst(sg_base);
    let slot = base + sg_rank;
    if (keep && slot < arrayLength(&cand_data)) {
        cand_data[slot] = packed;
    }
}
@compute @workgroup_size(128)
fn prepare_fine(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid_v: vec3<u32>, @builtin(subgroup_invocation_id) sg_lid: u32) {
    let idx = (wg.x + wg.y * 32768u) * 128u + lid_v.x;
    let n_cand = min(atomicLoad(&cand_count[0]), arrayLength(&cand_data));
    var is_visible = false;
    var emit_pid = 0u;
    var bucket = 0u;
    var spd8 = 0u;
    var rect = 0x00FC0FC0u;
    if (idx < n_cand) {
        let use_packed_fine = (cull_params.particle_count <= 0x00FFFFFFu) && (hiz_params.w <= 4096u) && (hiz_params.h <= 4096u);
        let cd = cand_data[idx];
        let base_r = uniforms.half_size;
        let radius = select(max(0.45, base_r * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
        let r2_sq = radius * radius * 1.0002;
        let fx = uniforms.projection_matrix[0][0];
        let fy = uniforms.projection_matrix[1][1];
        let wf = f32(hiz_params.w);
        let hf = f32(hiz_params.h);
        let gen_base = hiz_params.gen_base;
        var do_fine = false;
        var px0 = 0; var px1 = 0; var py0 = 0; var py1 = 0;
        var cx = 0.0; var cy = 0.0; var rx_px = 0.0; var ry_px = 0.0; var d_m01 = 0.0; var front_key = 0u;
        is_visible = true;
        if (use_packed_fine) {
            emit_pid = cd.x & 0x00FFFFFFu;
            bucket = (cd.x >> 25u) & 15u;
            if ((cd.x & 0x01000000u) != 0u) {
                do_fine = true;
                px0 = i32(cd.y & 0xFFFu);
                py0 = i32((cd.y >> 12u) & 0xFFFu);
                px1 = px0 + i32((cd.y >> 24u) & 31u);
                py1 = py0 + i32(((cd.y >> 29u) & 7u) | ((cd.w >> 30u) << 3u));
                let d = bitcast<f32>((cd.z & 0x00FFFFFFu) << 7u);
                spd8 = cd.z >> 24u;
                cx = f32(cd.w & 0x7FFFu) * (1.0 / 1024.0) + f32(px0) - 16.0;
                cy = f32((cd.w >> 15u) & 0x7FFFu) * (1.0 / 1024.0) + f32(py0) - 16.0;
                let inv_d = 1.0 / d;
                rx_px = abs(fx) * radius * inv_d * wf * 0.5;
                ry_px = abs(fy) * radius * inv_d * hf * 0.5;
                d_m01 = d - 0.01;
                front_key = depth_key(max(0.01, d_m01 - radius));
            } else {
                spd8 = cd.y;
            }
        } else {
            bucket = cd.x >> 28u;
            emit_pid = cd.x & 0x0FFFFFFFu;
            spd8 = cd.y;
            let pos_sim = unpackPos(particles[emit_pid]);
            let vp = (uniforms.view_matrix * vec4f(pos_sim + vec3f(0.0, 0.0, uniforms.render_z_offset), 1.0)).xyz;
            let d = -vp.z;
            if (d > radius + 0.2) {
                let inv_d = 1.0 / d;
                cx = (fx * vp.x * inv_d * 0.5 + 0.5) * wf;
                cy = (fy * vp.y * inv_d * 0.5 + 0.5) * hf;
                rx_px = abs(fx) * radius * inv_d * wf * 0.5;
                ry_px = abs(fy) * radius * inv_d * hf * 0.5;
                px0 = max(0, i32(ceil(cx - rx_px - 0.52)));
                px1 = min(i32(hiz_params.w) - 1, i32(floor(cx + rx_px - 0.48)));
                py0 = max(0, i32(ceil(cy - ry_px - 0.52)));
                py1 = min(i32(hiz_params.h) - 1, i32(floor(cy + ry_px - 0.48)));
                d_m01 = d - 0.01;
                front_key = depth_key(max(0.01, d_m01 - radius));
                do_fine = (px0 <= px1 && py0 <= py1 && (px1 - px0) <= 24 && (py1 - py0) <= 24);
                if (px0 > px1 || py0 > py1) { is_visible = false; }
            }
        }
        if (do_fine) {
            let inv_rx = 1.0 / max(rx_px, 1e-4);
            let inv_ry = 1.0 / max(ry_px, 1e-4);
            var fmin2_open = true;
            if ((px1 - px0) > 2 || (py1 - py0) > 2) {
                let f2_off = hiz_params.off_fmin2; let f2w = hiz_params.fmin2_w;
                let f2x0 = px0 >> 1u; let f2x1 = px1 >> 1u;
                let f2y0 = py0 >> 1u; let f2y1 = py1 >> 1u;
                if ((f2x1 - f2x0) <= 1 && (f2y1 - f2y0) <= 1) {
                    let br0 = f2_off + u32(f2y0) * f2w;
                    let br1 = br0 + select(0u, f2w, f2y1 != f2y0);
                    let m00 = hiz[br0 + u32(f2x0)] <= front_key;
                    let m10 = (f2x1 != f2x0) && hiz[br0 + u32(f2x1)] <= front_key;
                    let m01 = (f2y1 != f2y0) && hiz[br1 + u32(f2x0)] <= front_key;
                    let m11 = (f2x1 != f2x0 && f2y1 != f2y0) && hiz[br1 + u32(f2x1)] <= front_key;
                    if (!(m00 || m10 || m01 || m11)) {
                        fmin2_open = false;
                    } else {
                        px0 = max(px0, select(f2x1, f2x0, m00 || m01) << 1u);
                        px1 = min(px1, (select(f2x0, f2x1, m10 || m11) << 1u) + 1);
                        py0 = max(py0, select(f2y1, f2y0, m00 || m10) << 1u);
                        py1 = min(py1, (select(f2y0, f2y1, m01 || m11) << 1u) + 1);
                    }
                } else {
                    var bx2_0 = i32(hiz_params.w); var bx2_1 = -1; var by2_0 = i32(hiz_params.h); var by2_1 = -1;
                    for (var fy2 = f2y0; fy2 <= f2y1; fy2++) {
                        let dy_f2 = max(0.0, abs(f32(fy2 << 1u) + 1.0 - cy) - 0.52) * inv_ry;
                        let dy2 = dy_f2 * dy_f2;
                        if (dy2 >= 1.0) { continue; }
                        let x_span = (1.0 - dy2 * (0.5 + dy2 * (0.125 + 0.0625 * dy2))) * rx_px + 0.025;
                        let rx2_0 = max(f2x0, i32(ceil((cx - x_span - 1.5) * 0.5)));
                        let rx2_1 = min(f2x1, i32(floor((cx + x_span - 0.5) * 0.5)));
                        let brow = f2_off + u32(fy2) * f2w;
                        for (var fx2 = rx2_0; fx2 <= rx2_1; fx2++) {
                            if (hiz[brow + u32(fx2)] <= front_key) {
                                bx2_0 = min(bx2_0, fx2); bx2_1 = max(bx2_1, fx2);
                                by2_0 = min(by2_0, fy2); by2_1 = fy2; fx2 = bx2_1;
                            }
                        }
                    }
                    if (bx2_1 < 0) { fmin2_open = false; }
                    else {
                        px0 = max(px0, bx2_0 << 1u); px1 = min(px1, (bx2_1 << 1u) + 1);
                        py0 = max(py0, by2_0 << 1u); py1 = min(py1, (by2_1 << 1u) + 1);
                    }
                }
            }
            if (!fmin2_open || px0 > px1 || py0 > py1) {
                is_visible = false;
            } else {
                let pw = hiz_params.pad_w;
                var ox0 = i32(hiz_params.w); var ox1 = -1; var oy0 = i32(hiz_params.h); var oy1 = -1;
                for (var py = py0; py <= py1; py++) {
                    let dy_near = max(0.0, abs(f32(py) + 0.5 - cy) - 0.02) * inv_ry;
                    let dy2 = dy_near * dy_near;
                    if (dy2 >= 1.0) { continue; }
                    let x_span = (1.0 - dy2 * (0.5 + dy2 * (0.125 + 0.0625 * dy2))) * rx_px + 0.025;
                    let rx0 = max(px0, i32(ceil(cx - x_span - 0.5)));
                    let rx1 = min(px1, i32(floor(cx + x_span - 0.5)));
                    let row = u32(py) * pw;
                    for (var px = rx0; px <= rx1; px++) {
                        let dx_near = max(0.0, abs(f32(px) + 0.5 - cx) - 0.02) * inv_rx;
                        let r2_near = dx_near * dx_near + dy2;
                        if (r2_near >= 1.0) { continue; }
                        let c = hiz[row + u32(px)];
                        if (c > gen_base) {
                            if (c > front_key) { continue; }
                            let d_occ = bitcast<f32>(0x7f800000u - ((c & 0x00FFFFFFu) << 7u));
                            let dz = d_m01 - d_occ;
                            if (uniforms.scene_id == 8u && dz > 0.0 && dz * dz > r2_sq * (1.0 - r2_near)) { continue; }
                        }
                        ox0 = min(ox0, px); ox1 = max(ox1, px); oy0 = min(oy0, py); oy1 = py; px = ox1;
                    }
                }
                if (ox1 < 0) {
                    is_visible = false;
                } else if (rx_px >= 1e-4 && ry_px >= 1e-4) {
                    let c0 = vec2f(cx, cy); let sc = vec2f(inv_rx, inv_ry);
                    let lo = clamp((vec2f(f32(ox0), f32(oy0)) - RECT_PAD_PX - c0) * sc, vec2f(-1.0), vec2f(1.0));
                    let hi = clamp((vec2f(f32(ox1 + 1), f32(oy1 + 1)) + RECT_PAD_PX - c0) * sc, vec2f(-1.0), vec2f(1.0));
                    let ql6 = vec2u(clamp(floor((lo + 1.0) * 31.5 - 0.05), vec2f(0.0), vec2f(63.0)));
                    let qh6 = vec2u(clamp(ceil((hi + 1.0) * 31.5 + 0.05), vec2f(0.0), vec2f(63.0)));
                    rect = ql6.x | (qh6.x << 6u) | (ql6.y << 12u) | (qh6.y << 18u);
                }
            }
        }
    }
    let m = subgroupBallot(is_visible).x;
    let sg_cnt = countOneBits(m);
    let sg_rank = countOneBits(m & ((1u << sg_lid) - 1u));
    let b_first = subgroupMin(select(0xFFFFFFFFu, bucket, is_visible));
    let same_b = subgroupAll(!is_visible || bucket == b_first);
    let v_word = emit_pid >> 5u;
    let v_bit = 1u << (emit_pid & 31u);
    let vw0 = subgroupMin(select(0xFFFFFFFFu, v_word, is_visible));
    let vm0 = is_visible && (v_word == vw0);
    let vo0 = subgroupOr(select(0u, v_bit, vm0));
    let vrem = is_visible && !vm0;
    let vw1 = subgroupMin(select(0xFFFFFFFFu, v_word, vrem));
    let vm1 = vrem && (v_word == vw1);
    let vo1 = subgroupOr(select(0u, v_bit, vm1));
    let is_elect = subgroupElect();
    var sg_base = 0u;
    if (is_elect) {
        if (vw0 != 0xFFFFFFFFu) { atomicOr(&vis_bits[vw0], vo0); }
        if (vw1 != 0xFFFFFFFFu) { atomicOr(&vis_bits[vw1], vo1); }
        if (same_b && sg_cnt > 0u) {
            sg_base = atomicAdd(&bucket_args[b_first * 4u + 1u], sg_cnt) + atomicLoad(&bucket_args[b_first * 4u + 3u]);
        }
    }
    if (vrem && !vm1) {
        atomicOr(&vis_bits[v_word], v_bit);
    }
    let base = subgroupBroadcastFirst(sg_base);
    if (is_visible) {
        var slot = base + sg_rank;
        if (!same_b) {
            slot = atomicAdd(&bucket_args[bucket * 4u + 1u], 1u) + atomicLoad(&bucket_args[bucket * 4u + 3u]);
        }
        visible[slot] = VisibleInstance(emit_pid, rect | (spd8 << 24u));
    }
}`;
                this.device.pushErrorScope('validation');
                try {
                    const mod = this.device.createShaderModule({ label: 'spherePrepare_split', code: splitCode });
                    const [cCoarse, cFine] = await Promise.all([
                        this.device.createComputePipelineAsync({ label: 'prepare_coarse fluid pipeline', layout: 'auto', compute: { module: mod, entryPoint: 'prepare_coarse', constants: submergeConstants } }),
                        this.device.createComputePipelineAsync({ label: 'prepare_fine fluid pipeline', layout: 'auto', compute: { module: mod, entryPoint: 'prepare_fine' } }),
                    ]);
                    const err = await this.device.popErrorScope();
                    if (!err) {
                        prepareCoarseFluidPipe = cCoarse;
                        prepareFineFluidPipe = cFine;
                    } else {
                        console.warn('spherePrepare split fallback:', err.message);
                    }
                } catch (e) {
                    await this.device.popErrorScope().catch(() => {});
                    console.warn('spherePrepare split fallback:', e);
                }
            }
        }
        this.prepareCoarseFluidPipeline = prepareCoarseFluidPipe;
        this.prepareFineFluidPipeline = prepareFineFluidPipe;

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
        let fluidDepthPipe = null;
        let compositePipe = null;
        let compositeAboveTilePipe = null;
        const spherePipeLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.sphereLayout] });
        if (this.gpuCaps.f16 && !this.highQuality) {
            const f16SphereCode = 'enable f16;\n' + sphereCode
                .replace(blockRe('F16_UV_T'), 'vec2h')
                .replace(blockRe('F16_UV_OUT'), 'vec2h(c)')
                .replace(blockRe('F16_COLOR_T'), 'vec4h')
                .replace(blockRe('F16_COLOR_OUT'), 'vec4h(vec3h(color_rim.rgb * uniforms.fluid_params.x), f16(color_rim.a * uniforms.fluid_params.y * rim_fade))')
                .replace(blockRe('F16_FS_SHADE'), `let normalxy = input.uv;
    let r2 = dot(normalxy, normalxy);
    if (!(r2 <= 1.0h)) {
        discard;
    }
    let normalz = sqrt(1.0h - r2);

    let ca = f16(uniforms.fluid_params.z);
    let sa = f16(uniforms.fluid_params.w);
    let cm = ca - sa;
    let cp = ca + sa;
    let total_lighting = 0.4h
        + max(0.0h, normalxy.x * (f16(L1_S) * cm) + normalxy.y * f16(L1_S) + normalz * (f16(L1_S) * cp))
        + max(0.0h, normalxy.x * (f16(L2_X) * cm) + normalxy.y * f16(L2_Y) + normalz * (f16(L2_X) * cp))
        + max(0.0h, normalxy.y * f16(L3_Y) + normalz * f16(L3_Z));

    let rim_base = 1.0h - normalz;
    let rim_lighting = rim_base * rim_base * input.color_rim.a;

    return vec4f(vec3f(input.color_rim.rgb * total_lighting + vec3h(rim_lighting)), 1.0);`);
            this.device.pushErrorScope('validation');
            try {
                const mod = this.device.createShaderModule({ label: 'sphere_f16', code: f16SphereCode + drops });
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

            const f16SsfrCode = 'enable f16;\n' + ssfrCode
                .replace(blockRe('COMP_F16_ALIAS'), 'alias cf = f16;\nalias c3 = vec3h;')
                .replace(/\/\*DEPTH_UV_T\*\/vec2f\/\*END_DEPTH_UV_T\*\//g, 'vec2h')
                .replace(/\/\*DEPTH_SPD_T\*\/f32\/\*END_DEPTH_SPD_T\*\//g, 'f16')
                .replace(
                    blockRe('DEPTH_FS_BODY'),
                    'let r2 = dot(input.uv, input.uv);\n    if (!(r2 <= 1.0h)) {\n        discard;\n    }\n    return vec4f(f32(input.speed_norm), 0.0, 0.0, 1.0);',
                );
            this.device.pushErrorScope('validation');
            try {
                const mod = this.device.createShaderModule({ label: 'ssfr_f16', code: f16SsfrCode });
                const [candDepth, candComp, candCompAbove] = await Promise.all([
                    this.device.createRenderPipelineAsync({
                        label: 'ssfr fluid depth+speed f16 pipeline',
                        layout: ssfrSplatPipelineLayout,
                        vertex: { module: mod, entryPoint: 'vs_depth', buffers: fluidDepthVertexBuffers },
                        fragment: { module: mod, entryPoint: 'fs_depth', targets: [{ format: 'r8unorm' }] },
                        primitive: { topology: 'triangle-strip' },
                        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
                    }),
                    this.device.createRenderPipelineAsync({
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
                    }),
                    this.device.createRenderPipelineAsync({
                        label: 'ssfr water composite above tile f16 pipeline',
                        layout: ssfrCompositePipelineLayout,
                        vertex: { module: mod, entryPoint: 'vs_composite_tile' },
                        fragment: {
                            module: mod,
                            entryPoint: 'fs_composite_above_tile',
                            constants: compositeConstants,
                            targets: [{ format: this.presentationFormat }],
                        },
                        primitive: { topology: 'triangle-strip' },
                    }),
                ]);
                const err = await this.device.popErrorScope();
                if (!err) {
                    fluidDepthPipe = candDepth;
                    compositePipe = candComp;
                    compositeAboveTilePipe = candCompAbove;
                    this.usingCompositeF16 = true;
                } else {
                    console.warn('ssfr f16 fallback:', err.message);
                }
            } catch (e) {
                await this.device.popErrorScope().catch(() => {});
                console.warn('ssfr f16 fallback:', e);
            }
        }

        let buildCoarsePipe = null;
        if (this.gpuCaps.subgroupsScan256 && (this.gpuCaps.sgMin ?? 0) >= 16) {
            const sgHiZCode = 'enable subgroups;\nrequires subgroup_id;\n' + hiZBuild
                .replace(
                    `    @builtin(local_invocation_index) lid: u32,\n    @builtin(workgroup_id) wg_id: vec3<u32>,\n) {`,
                    `    @builtin(subgroup_id) sg_id: u32,\n    @builtin(subgroup_invocation_id) sg_lid: u32,\n    @builtin(subgroup_size) sg_size: u32,\n    @builtin(workgroup_id) wg_id: vec3<u32>,\n) {\n    let lid = sg_id * sg_size + sg_lid;`
                )
                .replace(blockRe('HIZ_WG_DECLS'), '')
                .replace(blockRe('HIZ_REDUCE_BODY'), `var sm = m;
    sm = min(sm, subgroupShuffleXor(sm, 1u));
    sm = min(sm, subgroupShuffleXor(sm, 2u));
    sm = min(sm, subgroupShuffleXor(sm, 4u));
    sm = min(sm, subgroupShuffleXor(sm, 8u));
    sm = max(sm, top_push);
    if (ci == 0u) {
        hiz[hiz_params.off_super + sidx] = sm;
        wg_s_out[si] = sm;
    }
    workgroupBarrier();
    let mm = subgroupMin(wg_s_out[lid & 15u]);
    if (lid == 0u) {
        hiz[hiz_params.off_mega + midx] = max(mm, mega_in);
    }`);
            this.device.pushErrorScope('validation');
            try {
                const mod = this.device.createShaderModule({ label: 'hiZBuild_sg', code: sgHiZCode });
                const cand = await this.device.createComputePipelineAsync({
                    label: 'sphere build_coarse subgroups pipeline',
                    layout: 'auto',
                    compute: { module: mod, entryPoint: 'build_coarse' },
                });
                const err = await this.device.popErrorScope();
                if (!err) buildCoarsePipe = cand;
            } catch (e) {
                await this.device.popErrorScope().catch(() => {});
            }
        }

        const prepareModule = (prepareFluidPipe && prepareParticlesPipe) ? null : this.device.createShaderModule({ label: 'spherePrepare', code: spherePrepareCode });

        const isHighCapacity = this.particleCapacity >= 6000000;
        const thick = this._thickConfig(isHighCapacity);

        this._hiZBuildModule = hiZBuildModule;
        this._ssfrModule = ssfrModule;
        this._ssfrSplatPipelineLayout = ssfrSplatPipelineLayout;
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
            this.finalizeCandPipeline,
            this.bucketSortPipeline,
            this.finalizeThickPipeline,
            this.prepareFluidPipeline,
            this.prepareParticlesPipeline,
            this.bakeFoamLutPipeline,
            this.scenePipeline,
            this.blitPipeline,
            this.duckPipeline,
            this.duckRestorePipeline,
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
            this.bgCopyPipeline,
            this.compositeAboveTilePipeline,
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
            buildCoarsePipe ? Promise.resolve(buildCoarsePipe) : this.device.createComputePipelineAsync({
                label: 'sphere build_coarse pipeline',
                layout: 'auto',
                compute: { module: hiZBuildModule, entryPoint: 'build_coarse' },
            }),
            this.device.createComputePipelineAsync({
                label: 'row-slab bin cull pipeline',
                layout: 'auto',
                compute: { module: binCullModule, entryPoint: 'bin_cull', constants: { depth_bucket_count: this.depthBuckets } },
            }),
            this.device.createComputePipelineAsync({
                label: 'row-slab bin cull (pre-culled) pipeline',
                layout: 'auto',
                compute: { module: binCullModule, entryPoint: 'bin_cull_kept', constants: { depth_bucket_count: this.depthBuckets } },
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
                label: 'finalize cand args pipeline',
                layout: 'auto',
                compute: { module: hiZBuildModule, entryPoint: 'finalize_cand_args' },
            }),
            this.device.createComputePipelineAsync({
                label: 'bucket sort surviving bins pipeline',
                layout: 'auto',
                compute: { module: hiZBuildModule, entryPoint: 'bucket_sort_bins', constants: { depth_bucket_count: this.depthBuckets } },
            }),
            this.device.createComputePipelineAsync({
                label: 'finalize thickness args pipeline',
                layout: 'auto',
                compute: { module: hiZBuildModule, entryPoint: 'finalize_thick_args', constants: { thick_stride_shift: thick.shift, depth_bucket_count: this.depthBuckets } },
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
                    entryPoint: this.alpine ? 'fs_alpine' : 'fs_opaque',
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
            this.device.createRenderPipelineAsync({
                label: 'dirty duck restore pipeline',
                layout: duckRestorePipelineLayout,
                vertex: { module: duckModule, entryPoint: 'vs_restore' },
                fragment: {
                    module: duckModule,
                    entryPoint: 'fs_restore',
                    targets: [{ format: this.presentationFormat }],
                },
                primitive: { topology: 'triangle-list', cullMode: 'front' },
                depthStencil: { depthWriteEnabled: true, depthCompare: 'always', format: 'depth32float' },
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
            fluidDepthPipe ? Promise.resolve(fluidDepthPipe) : this.device.createRenderPipelineAsync({
                label: 'ssfr fluid depth+speed pipeline',
                layout: ssfrSplatPipelineLayout,
                vertex: {
                    module: ssfrModule,
                    entryPoint: this.alpine ? 'vs_sphere' : 'vs_depth',
                    buffers: fluidDepthVertexBuffers,
                },
                fragment: {
                    module: ssfrModule,
                    entryPoint: this.alpine ? 'fs_sphere' : 'fs_depth',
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
                    entryPoint: this.alpine ? 'vs_volume' : 'vs_thick',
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
            smoothClassifyOptPipe ? Promise.resolve(smoothClassifyOptPipe) : this.device.createComputePipelineAsync({
                label: 'ssfr smooth classify_tiles pipeline',
                layout: 'auto',
                compute: { module: ssfrSmoothModule, entryPoint: 'classify_tiles' },
            }),
            this.device.createComputePipelineAsync({
                label: 'ssfr smooth finalize_smooth_args pipeline',
                layout: 'auto',
                compute: { module: ssfrSmoothModule, entryPoint: 'finalize_smooth_args' },
            }),
            smoothH2OptPipe ? Promise.resolve(smoothH2OptPipe) : this.device.createComputePipelineAsync({
                label: 'ssfr smooth_h2 pipeline',
                layout: 'auto',
                compute: { module: ssfrSmoothModule, entryPoint: 'smooth_h2' },
            }),
            smoothV2OptPipe ? Promise.resolve(smoothV2OptPipe) : this.device.createComputePipelineAsync({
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
            this.device.createRenderPipelineAsync({
                label: 'ssfr bg copy pipeline',
                layout: bgCopyPipelineLayout,
                vertex: { module: ssfrModule, entryPoint: 'vs_fullscreen' },
                fragment: {
                    module: ssfrModule,
                    entryPoint: 'fs_bg_copy',
                    targets: [{ format: this.presentationFormat }],
                },
                primitive: { topology: 'triangle-list' },
            }),
            compositeAboveTilePipe ? Promise.resolve(compositeAboveTilePipe) : this.device.createRenderPipelineAsync({
                label: 'ssfr water composite above tile pipeline',
                layout: ssfrCompositePipelineLayout,
                vertex: { module: ssfrModule, entryPoint: 'vs_composite_tile' },
                fragment: {
                    module: ssfrModule,
                    entryPoint: this.alpine ? 'fs_surge' : 'fs_composite_above_tile',
                    constants: compositeConstants,
                    targets: [{ format: this.presentationFormat }],
                },
                primitive: { topology: 'triangle-strip' },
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
                { binding: 16, resource: { buffer: this.camWaterBuffer } },
                { binding: 17, resource: { buffer: this.thickArgsBuffer } },
                { binding: 18, resource: { buffer: this.smoothTileIndirectBuf } },
                { binding: 19, resource: { buffer: this.bucketArgsBuffer } },
            ],
        });
        this._rebuildFinalizeSurviveBindGroups();
        this.smoothFinalizeBG = this.device.createBindGroup({
            layout: this.smoothFinalizePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 7, resource: { buffer: this.smoothTileIndirectBuf } },
                { binding: 15, resource: { buffer: this.camWaterBuffer } },
                { binding: 16, resource: { buffer: this.smoothCompArgsBuf } },
            ],
        });

        if (this.alpine) {
            this.mistDepthLayout = this.device.createBindGroupLayout({
                entries: ['depth', 'depth', 'float'].map((sampleType, binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType } })),
            });
            this.mistPipeline = await this.device.createRenderPipelineAsync({
                label: 'alpine spray',
                layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.ssfrSplatLayout, this.mistDepthLayout] }),
                vertex: { module: ssfrModule, entryPoint: 'vs_mist', buffers: fluidDepthVertexBuffers },
                fragment: {
                    module: ssfrModule, entryPoint: 'fs_mist',
                    targets: [{ format: this.presentationFormat, blend: {
                        color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
                        alpha: { srcFactor: 'zero', dstFactor: 'one' },
                    } }],
                },
                primitive: { topology: 'triangle-strip' },
            });
            this.forestPipeline = await this.device.createRenderPipelineAsync({
                label: 'alpine firs',
                layout: this.device.createPipelineLayout({ bindGroupLayouts: [sceneLayout] }),
                vertex: { module: sceneModule, entryPoint: 'vs_fir' },
                fragment: { module: sceneModule, entryPoint: 'fs_fir', targets: [{ format: this.presentationFormat }] },
                primitive: { topology: 'triangle-list' },
                depthStencil: { depthWriteEnabled: true, depthCompare: 'greater', format: 'depth32float' },
            });
        }
        this.sceneBindGroup = this.device.createBindGroup({
            layout: sceneLayout,
            entries: [
                ...this.envEntries,
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.blockBuffer } },
            ],
        });
        this.blitLayout = blitLayout;
        this.duckLayout = duckLayout;
        this.duckRestoreLayout = duckRestoreLayout;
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
        this._bgDucksPassDescLoad = {
            colorAttachments: [{ view: null, loadOp: 'load', storeOp: 'store' }],
            depthStencilAttachment: { view: null, depthLoadOp: 'load', depthStoreOp: 'store' },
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
            depthStencilAttachment: { view: null, depthReadOnly: true },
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
        this.bgCacheValid = false;
        this.invalidateCull();
        if (next === 'fluid') {
            this._destroyParticlesDepth();
            if (!this.fluidTargetsAllocated && this.texW > 0 && this.texH > 0) {
                this.allocateFluidTargets(this.texW, this.texH);
            }
        } else {
            this.destroyFluidTargets();
            if (!this.depthTex && this.texW > 0 && this.texH > 0) {
                this._allocateParticlesDepth(this.texW, this.texH);
            }
        }
    }

    setFastSmooth(on) {
        this.fastSmooth = !!on;
    }

    get shellMassThreshold() {
        return f32ToF16Bits(SHELL_DENSITY_FRAC * REST_DENSITY);
    }

    // Thickness splats every stride-th visible record; thickness per splat scales by stride / 2 to keep absorption
    _thickConfig(isHighCapacity) {
        const stride = this.thickStrideOpt || (isHighCapacity ? 8 : 4);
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

    _createVisBitsBuffers() {
        const bytes = 4 * Math.max(1, Math.ceil(this.particleCapacity / 32));
        return [0, 1, 2].map((i) => this.device.createBuffer({
            label: `visibility bitset ${i}`,
            size: bytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        }));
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
        if (this.finalizeCandPipeline) {
            this.finalizeCandBindGroup = this.device.createBindGroup({
                layout: this.finalizeCandPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 12, resource: { buffer: this.candCountBuffer } },
                    { binding: 13, resource: { buffer: this.rectBuffer } },
                    { binding: 14, resource: { buffer: this.candArgsBuffer } },
                    { binding: 21, resource: { buffer: this.survSortedBuffer } },
                ],
            });
        }
        this.bucketSortBindGroup = this.device.createBindGroup({
            layout: this.bucketSortPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 12, resource: { buffer: this.survCountBuffer } },
                { binding: 13, resource: { buffer: this.survivingBuffer } },
                { binding: 14, resource: { buffer: this.survArgsBuffer } },
                { binding: 20, resource: { buffer: this.bucketCountsBuffer } },
                { binding: 21, resource: { buffer: this.survSortedBuffer } },
                { binding: 22, resource: { buffer: this.bucketArgsBuffer } },
                { binding: 23, resource: { buffer: this.cullParamsBuffer } },
            ],
        });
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

    _rebuildDuckRestoreBindGroup() {
        if (!this.cachedDepthView || !this.cachedColorView || !this.prevDuckBuffer) return;
        this.duckRestoreBindGroup = this.device.createBindGroup({
            layout: this.duckRestoreLayout,
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: { buffer: this.prevDuckBuffer } },
                { binding: 2, resource: this.cachedDepthView },
                { binding: 3, resource: this.cachedColorView },
            ],
        });
    }

    setDuckBuffer(newDuckBuffer) {
        this.duckBuffer = newDuckBuffer;
        this.bgCacheValid = false;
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
                    ...(this.alpine ? [{ binding: 17, resource: { buffer: this.cellMassBuffer } }] : []),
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
        const oldSurvSorted = this.survSortedBuffer;
        const oldRect = this.ownsRectBuffer ? this.rectBuffer : null;
        const oldVisBits = this.visBitsBufs;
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

        this.visBitsBufs = this._createVisBitsBuffers();
        this.visIdx = 0;
        this.visMarkIdx = 0;
        this.visValid = false;
        const maxSurvChunks = 1 + Math.floor(this.particleCapacity / 256) + this.maxActiveBins;
        this.survivingBuffer = this.device.createBuffer({
            label: 'surviving bin sub-chunks buffer',
            size: 8 * maxSurvChunks,
            usage: GPUBufferUsage.STORAGE,
        });
        this.survSortedBuffer = this.device.createBuffer({
            label: 'depth-bucketed surviving sub-chunks buffer',
            size: 8 * maxSurvChunks,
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
                compute: { module: this._hiZBuildModule, entryPoint: 'finalize_thick_args', constants: { thick_stride_shift: thick.shift, depth_bucket_count: this.depthBuckets } },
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
                    { binding: 16, resource: { buffer: this.camWaterBuffer } },
                    { binding: 17, resource: { buffer: this.thickArgsBuffer } },
                    { binding: 18, resource: { buffer: this.smoothTileIndirectBuf } },
                    { binding: 19, resource: { buffer: this.bucketArgsBuffer } },
                ],
            });
            this._thickStride = thick.stride;
        }

        this.lastCullPosIdx = 0;
        this.invalidateCull();
        if (oldSurviving || oldSurvSorted || oldRect || oldBinKeep || oldVisBits) {
            this.device.queue.onSubmittedWorkDone().then(() => {
                oldSurviving?.destroy();
                oldSurvSorted?.destroy();
                oldRect?.destroy();
                oldBinKeep?.destroy();
                if (oldVisBits) for (const b of oldVisBits) b.destroy();
            }).catch(() => {});
        }
    }

    invalidateCull() {
        this.cullValid = false;
        this.visValid = false;
    }

    // Called on river reset: bin bounds stay untrusted until the next live sim frame rewrites them
    invalidateBins() {
        this.binsValid = false;
        this.bgCacheValid = false;
        this.prevDuckCount = 0;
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
        this.thickStaticDepthTex?.destroy();
        this.fluidTargetsAllocated = false;
        this.thickStaticDepthValid = false;
        this.bgCacheValid = false;
    }

    allocateFluidTargets(w, h) {
        this.destroyFluidTargets();
        const hw = this.highQuality ? w : Math.max(1, w >> 1);
        const hh = this.highQuality ? h : Math.max(1, h >> 1);
        const tilesX = Math.ceil(w / 16);
        const tilesY = Math.ceil(h / 16);
        const numTiles = tilesX * tilesY;
        const speedRowWords = Math.ceil(w / 8);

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
        const speedBufBytes = Math.max(4, speedRowWords * Math.ceil(h / 2) * 4);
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
            label: 'ssfr thickness',
            size: [hw, hh, 1],
            format: 'r16float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.thickStaticDepthTex = this.highQuality ? null : this.device.createTexture({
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
        this.thickStaticDepthView = this.thickStaticDepthTex?.createView() ?? this.cachedDepthView;

        if (this.alpine) {
            this.mistDepth = this.device.createBindGroup({
                layout: this.mistDepthLayout,
                entries: [this.cachedDepthView, this.fluidZView, this.thickView].map((resource, binding) => ({ binding, resource })),
            });
        }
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
                { binding: 17, resource: this.nearestSampler },
            ],
        }));
        this.smoothH2BG = bgDepthViews.map((bgDepthView) => this.device.createBindGroup({
            layout: this.smoothH2Pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 18, resource: this.thickView },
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
                { binding: 18, resource: this.thickView },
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
                ...this.envEntries,
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
                { binding: 1, resource: depthView },
                ...(this.alpine ? [{ binding: 17, resource: { buffer: this.cellMassBuffer } }] : []),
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
                { binding: 14, resource: { buffer: this.smoothActiveTilesBuf } },
            ],
        });
        this.ssfrCompositeBindGroupFast = bgPairs.map(([c, d]) => makeCompositeBG(this.fluidDepthAView, c, d));
        this.ssfrCompositeBindGroupFull = bgPairs.map(([c, d]) => makeCompositeBG(this.fluidDepthBView, c, d));
        this.bgCopyBG = bgPairs.map(([c]) => this.device.createBindGroup({
            layout: this.bgCopyLayout,
            entries: [{ binding: 3, resource: c }],
        }));

        this._bgDucksPassDesc.colorAttachments[0].view = this.bgColorView;
        this._bgDucksPassDesc.depthStencilAttachment.view = this.bgDepthZView;
        this._bgDucksPassDescLoad.colorAttachments[0].view = this.bgColorView;
        this._bgDucksPassDescLoad.depthStencilAttachment.view = this.bgDepthZView;
        this._fluidDepthPassDescClear.colorAttachments[0].view = this.fluidSpeedAView;
        this._fluidDepthPassDescClear.depthStencilAttachment.view = this.fluidZView;
        this._fluidDepthPassDescLoad.colorAttachments[0].view = this.fluidSpeedAView;
        this._fluidDepthPassDescLoad.depthStencilAttachment.view = this.fluidZView;
        this._fluidThickPassDesc.colorAttachments[0].view = this.thickView;
        this._fluidThickPassDesc.depthStencilAttachment.view = this.thickStaticDepthView;
        this._downsampleStaticDepthPassDesc.depthStencilAttachment.view = this.thickStaticDepthView;
        this.fluidTargetsAllocated = true;
        this.thickStaticDepthValid = false;
        this.bgCacheValid = false;
    }

    _rebuildHiZBindGroups() {
        this.markBindGroups = [0, 1].map((idx) => [0, 1, 2].map((vi) => this.device.createBindGroup({
            layout: this.markPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.renderUniformBuffer } },
                { binding: 2, resource: { buffer: this.cullParamsBuffer } },
                { binding: 3, resource: { buffer: this.hiZPyramidBuffer } },
                { binding: 7, resource: { buffer: this.camWaterBuffer } },
                { binding: 8, resource: { buffer: this.cellMassBuffer } },
                { binding: 9, resource: { buffer: this.hiZParamsBuffer } },
                { binding: 10, resource: { buffer: this.visBitsBufs[vi] } },
                { binding: 11, resource: { buffer: this.staticCoverBuffer } },
            ],
        })));
        this.markBinsBindGroups = [0, 1].map((idx) => [0, 1, 2].map((vi) => this.device.createBindGroup({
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
                { binding: 10, resource: { buffer: this.visBitsBufs[vi] } },
                { binding: 11, resource: { buffer: this.staticCoverBuffer } },
            ],
        })));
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
                { binding: 12, resource: { buffer: this.bucketCountsBuffer } },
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
                { binding: 12, resource: { buffer: this.bucketCountsBuffer } },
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
        this.prepareBindGroups = [0, 1].map((idx) => [0, 1].map((vi) => this.device.createBindGroup({
            layout: this.prepareBindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.renderUniformBuffer } },
                { binding: 2, resource: { buffer: this.cullParamsBuffer } },
                { binding: 3, resource: { buffer: this.hiZPyramidBuffer } },
                { binding: 4, resource: { buffer: this.posBufs[idx ^ 1] } },
                { binding: 6, resource: { buffer: this.survSortedBuffer } },
                { binding: 7, resource: { buffer: this.rectBuffer } },
                { binding: 8, resource: { buffer: this.hiZParamsBuffer } },
                { binding: 9, resource: { buffer: this.camWaterBuffer } },
                { binding: 10, resource: { buffer: this.cellMassBuffer } },
                { binding: 11, resource: { buffer: this.visBitsBufs[vi] } },
                { binding: 12, resource: { buffer: this.bucketArgsBuffer } },
            ],
        })));
        if (this.prepareCoarseFluidPipeline && this.prepareFineFluidPipeline) {
            this.prepareCoarseFluidBGs = [0, 1].map((idx) => this.device.createBindGroup({
                layout: this.prepareCoarseFluidPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: this.posBufs[idx] } },
                    { binding: 1, resource: { buffer: this.renderUniformBuffer } },
                    { binding: 2, resource: { buffer: this.cullParamsBuffer } },
                    { binding: 3, resource: { buffer: this.hiZPyramidBuffer } },
                    { binding: 6, resource: { buffer: this.survSortedBuffer } },
                    { binding: 7, resource: { buffer: this.rectBuffer } },
                    { binding: 8, resource: { buffer: this.hiZParamsBuffer } },
                    { binding: 9, resource: { buffer: this.camWaterBuffer } },
                    { binding: 10, resource: { buffer: this.cellMassBuffer } },
                    { binding: 12, resource: { buffer: this.candCountBuffer } },
                ],
            }));
            this.prepareFineFluidBGs = [0, 1].map((idx) => [0, 1].map((vi) => this.device.createBindGroup({
                layout: this.prepareFineFluidPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: this.posBufs[idx] } },
                    { binding: 1, resource: { buffer: this.renderUniformBuffer } },
                    { binding: 2, resource: { buffer: this.cullParamsBuffer } },
                    { binding: 3, resource: { buffer: this.hiZPyramidBuffer } },
                    { binding: 4, resource: { buffer: this.posBufs[idx ^ 1] } },
                    { binding: 7, resource: { buffer: this.rectBuffer } },
                    { binding: 8, resource: { buffer: this.hiZParamsBuffer } },
                    { binding: 11, resource: { buffer: this.visBitsBufs[vi] } },
                    { binding: 12, resource: { buffer: this.candCountBuffer } },
                    { binding: 13, resource: { buffer: this.bucketArgsBuffer } },
                ],
            })));
        }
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

    _destroyParticlesDepth() {
        if (!this.depthTex) return;
        this.depthTex.destroy();
        this.depthTex = null;
        this.depthView = null;
        this._mainPassDesc.depthStencilAttachment.view = null;
    }

    _allocateParticlesDepth(w, h) {
        this._destroyParticlesDepth();
        const transientBit = this.gpuCaps.transientAttachment || 0;
        this.depthTex = this.device.createTexture({
            label: 'particles transient depth buffer',
            size: [w, h, 1],
            format: 'depth32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | transientBit,
        });
        this.depthView = this.depthTex.createView();
        this._mainPassDesc.depthStencilAttachment.view = this.depthView;
    }

    allocateTargets(w, h) {
        w = Math.max(1, Math.trunc(w));
        h = Math.max(1, Math.trunc(h));
        this._destroyParticlesDepth();
        if (this.cachedColorTex) {
            this.cachedColorTex.destroy();
            this.cachedDepthTex.destroy();
        }
        this.texW = w;
        this.texH = h;
        this.sceneCacheValid = false;
        this.bgCacheValid = false;
        this.cullValid = false;
        this.visValid = false;
        this._updateHiZLayout(w, h);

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
        this._rebuildDuckRestoreBindGroup();

        this._cachePassDesc.colorAttachments[0].view = this.cachedColorView;
        this._cachePassDesc.depthStencilAttachment.view = this.cachedDepthView;

        if (this.renderMode === 'fluid') {
            this.allocateFluidTargets(w, h);
        } else {
            this.destroyFluidTargets();
            this._allocateParticlesDepth(w, h);
        }
    }

    _bakeThickStaticDepth(commandEncoder) {
        if (this.highQuality) { this.thickStaticDepthValid = true; return; }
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
            if (this.alpine) {
                cPass.setPipeline(this.forestPipeline);
                cPass.draw(3 * 8 * 9, 24000);
            }
            cPass.end();

            const bakePass = commandEncoder.beginComputePass();
            bakePass.setPipeline(this.bakeStaticCoverPipeline);
            bakePass.setBindGroup(0, this.bakeStaticCoverBindGroup);
            bakePass.dispatchWorkgroups(Math.ceil((this.hiZPadW >> 1) / 16), Math.ceil((this.hiZPadH >> 1) / 16), 1);
            bakePass.end();

            this.sceneCacheValid = true;
            this.thickStaticDepthValid = false;
            this.bgCacheValid = false;
        }
        if (this.fluidTargetsAllocated && !this.thickStaticDepthValid) {
            this._bakeThickStaticDepth(commandEncoder);
        }
    }

    // Hoisted into the simulator's single pre-pass blit batch!
    prepareCull(commandEncoder, numParticles, willSort = false, cameraChanged = false) {
        const d = this.cullParamsData;
        const thr = this.shellMassThreshold;
        const en = this.shellCull ? 1 : 0;
        const markAll = !this.visValid || cameraChanged;
        const visCtrl = (markAll ? 1 : 0) | ((this.visFrame & 15) << 1);
        if (numParticles !== this.lastParticleCount || d[1] !== thr || d[2] !== en) {
            d[0] = numParticles;
            d[1] = thr;
            d[2] = en;
            d[3] = visCtrl;
            this.device.queue.writeBuffer(this.cullParamsBuffer, 0, d);
            this.lastParticleCount = numParticles;
        } else if (d[3] !== visCtrl) {
            d[3] = visCtrl;
            this.device.queue.writeBuffer(this.cullParamsBuffer, 12, d.subarray(3, 4));
        }
        if (numParticles > 0) {
            this.visFrame = (this.visFrame + 1) & 15;
            this.visCarryActive = !!(willSort && !markAll);
            this.visMarkIdx = this.visCarryActive ? 2 : this.visIdx;
            commandEncoder.clearBuffer(this.visBitsBufs[this.visIdx ^ 1]);
            if (this.visCarryActive) {
                commandEncoder.clearBuffer(this.visBitsBufs[2]);
            }
            this.hiZGen++;
            if (this.hiZGen > 255 || this.hiZNeedsClear) {
                this.hiZGen = 1;
                this.hiZNeedsClear = false;
                commandEncoder.clearBuffer(this.hiZPyramidBuffer);
            }
            this.hiZParamsData[13] = (this.hiZGen << 24) >>> 0;
            this.device.queue.writeBuffer(this.hiZParamsBuffer, 52, this.hiZGenView);
            if (!this.sceneCacheValid) {
                commandEncoder.clearBuffer(this.staticCoverBuffer);
            }
            commandEncoder.clearBuffer(this.survCountBuffer, 0, 4);
            commandEncoder.clearBuffer(this.preSurvCountBuffer, 0, 4);
            commandEncoder.clearBuffer(this.candCountBuffer, 0, 4);
            commandEncoder.clearBuffer(this.bucketCountsBuffer);
            if (!this.binsValid) {
                commandEncoder.clearBuffer(this.bucketArgsBuffer);
            }
            return { carryVis: this.visCarryActive, visInIdx: this.visIdx };
        }
        return null;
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
            computePass.setBindGroup(0, this.markBinsBindGroups[posIdx][this.visMarkIdx]);
            computePass.dispatchWorkgroupsIndirect(this.survArgsBuffer, 0);
        } else {
            if (profiler && commandEncoder) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_mark');
            computePass.setPipeline(this.markPipeline);
            computePass.setBindGroup(0, this.markBindGroups[posIdx][this.visMarkIdx]);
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
            computePass.setPipeline(this.bucketSortPipeline);
            computePass.setBindGroup(0, this.bucketSortBindGroup);
            computePass.dispatchWorkgroups(1);
            if (this.renderMode === 'fluid' && this.prepareCoarseFluidPipeline && this.prepareFineFluidPipeline) {
                if (profiler && commandEncoder) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_prepare_coarse');
                computePass.setPipeline(this.prepareCoarseFluidPipeline);
                computePass.setBindGroup(0, this.prepareCoarseFluidBGs[posIdx]);
                computePass.dispatchWorkgroupsIndirect(this.survArgsBuffer, 0);
                computePass.setPipeline(this.finalizeCandPipeline);
                computePass.setBindGroup(0, this.finalizeCandBindGroup);
                computePass.dispatchWorkgroups(1);
                if (profiler && commandEncoder) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_prepare_fine');
                computePass.setPipeline(this.prepareFineFluidPipeline);
                computePass.setBindGroup(0, this.prepareFineFluidBGs[posIdx][this.visIdx ^ 1]);
                computePass.dispatchWorkgroupsIndirect(this.candArgsBuffer, 0);
                computePass.setPipeline(this.prepareFluidPipeline);
                computePass.setBindGroup(0, this.prepareBindGroups[posIdx][this.visIdx ^ 1]);
                computePass.dispatchWorkgroupsIndirect(this.candArgsBuffer, 16);
            } else {
                if (profiler && commandEncoder) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_prepare');
                computePass.setPipeline(this.renderMode === 'fluid' ? this.prepareFluidPipeline : this.prepareParticlesPipeline);
                computePass.setBindGroup(0, this.prepareBindGroups[posIdx][this.visIdx ^ 1]);
                computePass.dispatchWorkgroupsIndirect(this.survArgsBuffer, 0);
            }
            this.visIdx ^= 1;
            this.visValid = true;
        }
        if (this.renderMode === 'fluid') {
            computePass.setPipeline(this.finalizeThickPipeline);
            computePass.setBindGroup(0, this.finalizeThickBindGroup);
            computePass.dispatchWorkgroups(1);
            this._smoothIndirectCleared = true;
        }
        this.lastCullPosIdx = posIdx;
        this.cullValid = true;
        return computePass;
    }

    // Standalone cull pass used only when paused and camera/canvas changed
    executeCullStandalone(commandEncoder, numParticles, posIdx = 0, cameraChanged = false) {
        if (numParticles <= 0) return;
        this.prepareCull(commandEncoder, numParticles, false, cameraChanged);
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
                if (!this.prevDuckBuffer || this.prevDuckBuffer.size < this.duckBuffer.size) {
                    this.prevDuckBuffer?.destroy();
                    this.prevDuckBuffer = this.device.createBuffer({
                        label: 'previous frame ducks buffer',
                        size: this.duckBuffer.size,
                        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                    });
                    this._rebuildDuckRestoreBindGroup();
                    this.bgCacheValid = false;
                    this.prevDuckCount = 0;
                }
                const fullBlit = !this.bgCacheValid || sceneDirty;
                const bgDesc = fullBlit ? this._bgDucksPassDesc : this._bgDucksPassDescLoad;
                const bgPass = commandEncoder.beginRenderPass(
                    profiler ? profiler.withRenderTimestamps(bgDesc, 'render_bgDucks') : bgDesc
                );
                if (fullBlit) {
                    bgPass.setPipeline(this.blitPipeline);
                    bgPass.setBindGroup(0, this.blitBindGroup);
                    bgPass.draw(3);
                    this.bgCacheValid = true;
                } else if (this.prevDuckCount > 0) {
                    bgPass.setPipeline(this.duckRestorePipeline);
                    bgPass.setBindGroup(0, this.duckRestoreBindGroup);
                    bgPass.draw(36, this.prevDuckCount);
                }
                bgPass.setPipeline(this.duckPipeline);
                bgPass.setBindGroup(0, this.duckBindGroup);
                bgPass.draw(36, duckCount);
                bgPass.end();
                commandEncoder.copyBufferToBuffer(this.duckBuffer, 0, this.prevDuckBuffer, 0, duckCount * 48);
                this.prevDuckCount = duckCount;
            } else {
                this.bgCacheValid = false;
                this.prevDuckCount = 0;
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
            for (let b = 0; b < this.depthBuckets; b++) {
                depthPass.drawIndirect(this.bucketArgsBuffer, b * 16);
            }
            depthPass.end();

            // 2. Quarter-Res Additive Thickness Splat w/ conservative static Early-Z (strided records, 0 underwater)
            const thickPass = commandEncoder.beginRenderPass(
                profiler ? profiler.withRenderTimestamps(this._fluidThickPassDesc, 'render_thick') : this._fluidThickPassDesc
            );
            thickPass.setPipeline(this.fluidThickPipeline);
            thickPass.setBindGroup(0, this.ssfrSplatBindGroups[this.lastCullPosIdx]);
            thickPass.setVertexBuffer(0, visBuf);
            for (let b = 0; b < this.depthBuckets; b++) {
                thickPass.drawIndirect(this.thickArgsBuffer, b * 16);
            }
            thickPass.end();

            // 3. Single-Pass Tiled Compute Narrow-Range Filter (classify -> H2 -> V2 -> fused H1+V1 when !fastSmooth)
            if (!this._smoothIndirectCleared) {
                commandEncoder.clearBuffer(this.smoothTileIndirectBuf, 0, 4);
            }
            this._smoothIndirectCleared = false;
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
            const compBG = (this.fastSmooth ? this.ssfrCompositeBindGroupFast : this.ssfrCompositeBindGroupFull)[bgIdx];
            compPass.setPipeline(this.bgCopyPipeline);
            compPass.setBindGroup(0, this.bgCopyBG[bgIdx]);
            compPass.drawIndirect(this.smoothCompArgsBuf, 0);
            compPass.setPipeline(this.compositeAboveTilePipeline);
            compPass.setBindGroup(0, compBG);
            compPass.drawIndirect(this.smoothCompArgsBuf, 16);
            compPass.setPipeline(this.fluidCompositePipeline);
            compPass.drawIndirect(this.smoothCompArgsBuf, 32);
            if (this.alpine) {
                compPass.setPipeline(this.mistPipeline);
                compPass.setBindGroup(0, this.ssfrSplatBindGroups[this.lastCullPosIdx]);
                compPass.setBindGroup(1, this.mistDepth);
                compPass.setVertexBuffer(0, visBuf);
                for (let b = 0; b < this.depthBuckets; b++) compPass.drawIndirect(this.bucketArgsBuffer, b * 16);
            }
            compPass.end();
            return;
        }

        // --- Fast Single-Pass Particles Render Mode ---
        if (!this.depthTex) {
            this._allocateParticlesDepth(this.texW, this.texH);
        }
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
            for (let b = 0; b < this.depthBuckets; b++) {
                pass.drawIndirect(this.bucketArgsBuffer, b * 16);
            }
        }

        pass.end();
    }
}
