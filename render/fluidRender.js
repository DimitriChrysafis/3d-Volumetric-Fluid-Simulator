import { f32ToF16Bits, blockRe, compileFirst, loadShader } from '../common.js?v=20261224c';

// High-performance Dual-Mode Renderer (Particles Mode + Photorealistic SSFR Fluid Mode):
// 1. Dynamic W x H pixel-center exact 6-level Hi-Z pyramid buffer (padW x padH: cover -> coarse -> super -> mega + coarse_fmin + fmin2)
//    seeded from static cachedDepthTex, push-down/pull-up build, exact row-slab B6 bin cull -> indirect sub-chunk prepare
//    with fmin2 fast reject and per-splat open-pixel quad rects, live cell_mass submergence probe
// 2. Cached raymarched static scene pre-pass (runs ONLY when camera, slope, or wood planks change!)
// 3. Particles Mode: Single TBDR-friendly render pass with optional shader-f16 flat varyings (32B vs 52B)
// brick_mass cells are scaled by fp * particleMass in p2g_1, so rest-density water is REST_DENSITY * fp per cell
// at every particle count (mirrors mls-mpm.js restDensity)
const REST_DENSITY = 4.0;

export class FluidRenderer {
    constructor(device, canvas, presentationFormat, renderUniformBuffer, blockBuffer, duckBuffer, gpuCaps, simulator) {
        this.device = device;
        this.canvas = canvas;
        this.presentationFormat = presentationFormat;
        this.renderUniformBuffer = renderUniformBuffer;
        this.blockBuffer = blockBuffer;
        this.duckBuffer = duckBuffer;
        this.gpuCaps = gpuCaps;
        this.simulator = simulator;
        this._readSimulatorBuffers();
        this.clearColor = { r: 0.973, g: 0.98, b: 0.988, a: 1.0 };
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
        this.wantMode = 'particles';
        this.fluidInitialized = false;
        this.fluidTargetsAllocated = false;
        this.fastSmooth = false;
        this.visIdx = 0;
        this.visMarkIdx = 0;
        this.visValid = false;
        this.visFrame = 0;
        this.visCarryActive = false;
        this.visBitsBufs = null;
    }

    _readSimulatorBuffers() {
        const sim = this.simulator;
        this.posBufs = sim.posBufs;
        this.cellMassBuffer = sim.cellVelF16Buffer;
        this.activeBinsBuffer = sim.activeBinsBuffer;
        this.renderBinBoundsBuffer = sim.renderBinBoundsBuffer;
        this.b6IndirectBuffer = sim.b6IndirectBuffer;
        this.maxActiveBins = sim.maxActiveBins;
        this.particleCapacity = sim.particleCapacity;
        // Per-visible-splat open-tile quad rect (unorm8x4), reusing groupPermBuffer, which is dead once the solver is done
        this.rectBuffer = sim.groupPermBuffer;
    }

    _buffer(label, size, usage) {
        return this.device.createBuffer({ label, size, usage });
    }

    _texture(label, width, height, format, usage) {
        return this.device.createTexture({ label, size: [width, height, 1], format, usage });
    }

    _bindGroup(layout, bindings) {
        return this.device.createBindGroup({
            layout,
            entries: Object.entries(bindings).map(([binding, resource]) => ({
                binding: Number(binding),
                resource: resource instanceof GPUBuffer ? { buffer: resource } : resource,
            })),
        });
    }

    async initialize() {
        const { device, gpuCaps, presentationFormat } = this;
        const sg32 = gpuCaps.subgroups && gpuCaps.sgMin === 32 && gpuCaps.sgMax === 32;
        this.sg32 = sg32;
        this.wantMode = this.renderMode;
        const [shared, submerge, posFns, sceneSdf, scene, duck, sphere, spherePrepare, hiZBuild, binCull] = await Promise.all([
            loadShader('render/common'),
            loadShader('render/submerge'),
            loadShader('mls-mpm/particlePos'),
            loadShader('mls-mpm/sceneSdf'),
            loadShader('render/scene'),
            loadShader('render/duck'),
            loadShader('render/sphere'),
            loadShader('render/spherePrepare'),
            loadShader('render/hiZBuild'),
            loadShader('render/binCull'),
        ]);
        const createModule = (label, ...code) => device.createShaderModule({ label, code: [...code, shared].join('\n') });
        const splatFns = [posFns, submerge];

        // --- Dynamic W x H Hi-Z pyramid uniform params + bin cull + submergence probe buffers ---
        const { STORAGE, UNIFORM, INDIRECT, COPY_SRC, COPY_DST } = GPUBufferUsage;
        this.hiZParamsBuffer = this._buffer('hi-z params uniform buffer', 64, UNIFORM | COPY_DST);
        this.depthBuckets = this.device.features.has('indirect-first-instance') ? 16 : 1;
        this._createChunkBuffers();
        this.bucketCountsBuffer = this._buffer('depth-bucket counts buffer', 8 * this.depthBuckets, STORAGE | COPY_DST);
        this.bucketArgsBuffer = this._buffer('depth-bucket drawIndirect buffer', 16 * this.depthBuckets, STORAGE | INDIRECT | COPY_SRC);
        this.survCountBuffer = this._buffer('surviving sub-chunk counter', 4, STORAGE | COPY_DST);
        this.survArgsBuffer = this._buffer('prepare 2D dispatch args', 16, STORAGE | INDIRECT | COPY_DST);
        this.candCountBuffer = this._buffer('coarse survivor counter', 4, STORAGE | COPY_DST);
        this.candArgsBuffer = this._buffer('coarse survivor 2D dispatch args + fallback args', 32, STORAGE | INDIRECT | COPY_SRC);
        this.camWaterBuffer = this._buffer('camera water submergence probe buffer', 16, STORAGE | UNIFORM);
        this.cullParamsBuffer = this._buffer('cull params buffer', 16, UNIFORM | COPY_DST);
        this.smoothTileIndirectBuf = this._buffer('ssfr smooth tile indirect buffer', 16, STORAGE | INDIRECT | COPY_DST);
        this.smoothCompArgsBuf = this._buffer('ssfr composite draw indirect args', 48, STORAGE | INDIRECT | COPY_DST);
        this.smoothParamsBuf = this._buffer('ssfr smooth params uniform buffer', 32, UNIFORM | COPY_DST);

        // --- Shared Scene / Particles Render Layouts ---
        const sceneLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
            ],
        });
        this.blitLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
            ],
        });
        this.duckLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
            ],
        });
        this.duckRestoreLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
                { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
            ],
        });
        this.sphereLayout = this.device.createBindGroupLayout({
            entries: [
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
            entries: [
                { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 13, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
            ],
        });
        this.ssfrCompositeLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
                { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
                { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
                { binding: 5, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
                { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
                { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
                { binding: 8, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
                { binding: 9, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 11, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
                { binding: 12, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 14, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
            ],
        });

        const pipelineLayout = (layout) => device.createPipelineLayout({ bindGroupLayouts: [layout] });
        const ssfrSplatPipelineLayout = pipelineLayout(this.ssfrSplatLayout);
        const ssfrCompositePipelineLayout = pipelineLayout(this.ssfrCompositeLayout);

        const boxConstants = {
            box_x: this.simulator.boxWidth,
            box_y: this.simulator.boxHeight,
            box_z: this.simulator.boxDepth,
            blocks_y: this.simulator.blocksY,
            blocks_z: this.simulator.blocksZ,
        };
        const submergeConstants = {
            ...boxConstants,
            submerge_thr: f32ToF16Bits(0.9),
            submerge_center_thr: f32ToF16Bits(1.4),
        };
        const bucketConstants = { depth_bucket_count: this.depthBuckets };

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
        const preparePipelineLayout = pipelineLayout(this.prepareBindGroupLayout);
        this.binCullBindGroupLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 12, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ],
        });
        const binCullPipelineLayout = pipelineLayout(this.binCullBindGroupLayout);

        const compute = (label, module, entryPoint, constants, layout = 'auto') => device.createComputePipelineAsync({
            label, layout, compute: { module, entryPoint, constants },
        });
        const draw = (label, layout, module, vs, fs, { format = presentationFormat, depthCompare, topology = 'triangle-list', cullMode, buffers } = {}) => device.createRenderPipelineAsync({
            label,
            layout,
            vertex: { module, entryPoint: vs, buffers },
            fragment: { module, entryPoint: fs, targets: format ? [{ format }] : [] },
            primitive: { topology, cullMode },
            depthStencil: depthCompare && { depthWriteEnabled: true, depthCompare, format: 'depth32float' },
        });

        // Splats: 8 B packed particle (slot 0) + 4 B open-tile quad rect (slot 1) in Particles mode.
        // Fluid mode packs (pid, 24-bit rect | 8-bit speed) into slot 0 instead.
        const rawStream = {
            arrayStride: 8,
            stepMode: 'instance',
            attributes: [{ shaderLocation: 0, offset: 0, format: 'uint32x2' }],
        };
        const visibleStream = {
            arrayStride: 8,
            stepMode: 'instance',
            attributes: [
                { shaderLocation: 0, offset: 0, format: 'uint32' },
                { shaderLocation: 1, offset: 4, format: 'uint32' },
            ],
        };
        const rectStream = {
            arrayStride: 4,
            stepMode: 'instance',
            attributes: [{ shaderLocation: 1, offset: 0, format: 'unorm8x4' }],
        };

        const compileSmooth = (code) => (label) => {
            const mod = createModule(label, code);
            return Promise.all(['classify_tiles', 'smooth_h2', 'smooth_v2', 'finalize_smooth_args', 'smooth_hv1_fused'].map((entry) => compute(`${label} ${entry}`, mod, entry)));
        };
        const sgLid = (code) => code.replace(
            `    @builtin(local_invocation_index) lid: u32,\n) {`,
            `    @builtin(subgroup_id) sg_id: u32,\n    @builtin(subgroup_invocation_id) sg_lid: u32,\n    @builtin(subgroup_size) sg_size: u32,\n) {\n    let lid = sg_id * sg_size + sg_lid;`,
        );
        const sgSmoothCode = (ssfrSmooth) => 'enable subgroups;\nrequires subgroup_id;\n' + sgLid(sgLid(ssfrSmooth))
            .replace(blockRe('CLASSIFY_MAX_BODY'), `let hw_sg = subgroupMax(max_hw);
    if (subgroupElect() && hw_sg > 0.0) {
        let hw_u = bitcast<u32>(hw_sg);
        if (hw_u > atomicLoad(&wg_max_stride)) {
            atomicMax(&wg_max_stride, hw_u);
        }
    }`)
            .replace(blockRe('SMOOTH_PACK_DECL'), '')
            .replace(blockRe('SMOOTH_PACK_BODY'), `let p = select(0u, 0x10000u | u32(round(clamp(out_s, 0.0, 1.0) * 255.0)), in_bounds && out_d <= 9e4);
    let h = p + subgroupShuffleDown(p, 1u);
    let q2x2 = h + subgroupShuffleDown(h, 16u);
    let cnt = q2x2 >> 16u;
    let v = select(0u, ((q2x2 & 0xFFFFu) + (cnt >> 1u)) / max(cnt, 1u), cnt > 0u);
    let b1 = subgroupShuffleDown(v, 2u);
    let b2 = subgroupShuffleDown(v, 4u);
    let b3 = subgroupShuffleDown(v, 6u);
    if ((lx & 7u) == 0u && (ly & 1u) == 0u && in_bounds) {
        speed_out[(u32(py) >> 1u) * params.speed_row_words + (u32(px) >> 3u)] = v | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }`);

        // Zero-barrier subgroup compaction: one ballot for 32-wide subgroups, exclusive adds for any other size
        const sgCompactBody = sg32 ? `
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
    let base = subgroupBroadcastFirst(sg_base);
    if (is_visible) {
        let slot = base + sg_rank;
        if (is_fluid) {
            visible[slot] = vec2<u32>(vis_pid, rect | (min(unpackSpeed9(vis_raw), 255u) << 24u));
        } else {
            visible[slot] = vis_raw;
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
    let base = subgroupBroadcastFirst(sg_base);
    if (is_visible) {
        let slot = base + sg_rank;
        if (is_fluid) {
            visible[slot] = vec2<u32>(vis_pid, rect | (min(unpackSpeed9(vis_raw), 255u) << 24u));
        } else {
            visible[slot] = vis_raw;
            rects[slot] = rect;
        }
    }`;
        const sgPrepareCode = () => 'enable subgroups;\n' + spherePrepare
            .replace(blockRe('WG_DECLS'), '')
            .replace(blockRe('PREP_BUILTIN'), sg32 ? '@builtin(subgroup_invocation_id) sg_lid: u32,' : '')
            .replace(blockRe('COMPACT_BODY'), sgCompactBody);
        const compilePrepare = (code) => (label) => {
            const mod = createModule(label, code, ...splatFns);
            return Promise.all([1, 0].map((is_fluid) => compute(
                `${label} ${is_fluid ? 'fluid' : 'particles'}`, mod, 'prepare', { ...submergeConstants, is_fluid }, preparePipelineLayout,
            )));
        };
        const compilePrepareFluid = (prepareFluid) => (label) => {
            const mod = createModule(label, prepareFluid, ...splatFns);
            return Promise.all([
                compute(`${label} coarse`, mod, 'prepare_coarse', submergeConstants),
                compute(`${label} fine`, mod, 'prepare_fine'),
            ]);
        };

        const spherePipelineLayout = pipelineLayout(this.sphereLayout);
        const compileSphere = (code) => (label) => draw(label, spherePipelineLayout, createModule(label, code, ...splatFns), 'vs', 'fs', {
            depthCompare: 'greater', topology: 'triangle-strip', buffers: [rawStream, rectStream],
        });
        const f16SphereCode = () => 'enable f16;\n' + sphere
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

        const compileSsfr = (code) => (label) => {
            const mod = createModule(label, code, ...splatFns);
            return Promise.all([
                draw(`${label} fluid depth + speed`, ssfrSplatPipelineLayout, mod, 'vs_depth', 'fs_depth', {
                    format: 'r8unorm', depthCompare: 'greater', topology: 'triangle-strip', buffers: [visibleStream],
                }),
                draw(`${label} water composite`, ssfrCompositePipelineLayout, mod, 'vs_composite', 'fs_composite'),
                draw(`${label} water composite above tile`, ssfrCompositePipelineLayout, mod, 'vs_composite_tile', 'fs_composite_above_tile', { topology: 'triangle-strip' }),
                draw('ssfr bg copy pipeline', ssfrCompositePipelineLayout, mod, 'vs_fullscreen', 'fs_bg_copy'),
            ]);
        };
        const f16SsfrCode = (ssfr) => 'enable f16;\n' + ssfr
            .replace(blockRe('COMP_F16_ALIAS'), 'alias cf = f16;\nalias c3 = vec3h;')
            .replace(blockRe('DEPTH_UV_T'), 'vec2h')
            .replace(blockRe('DEPTH_SPD_T'), 'f16')
            .replace(
                blockRe('DEPTH_FS_BODY'),
                'let r2 = dot(input.uv, input.uv);\n    if (!(r2 <= 1.0h)) {\n        discard;\n    }\n    return vec4f(f32(input.speed_norm), 0.0, 0.0, 1.0);',
            );

        const sgHiZCode = () => 'enable subgroups;\nrequires subgroup_id;\n' + hiZBuild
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
        if (sm > super_in) { hiz[hiz_params.off_super + sidx] = sm; }
        wg_s_out[si] = sm;
    }
    workgroupBarrier();
    if (sg_id == 0u) {
        let mm = max(subgroupMin(wg_s_out[lid & 15u]), mega_in);
        if (lid == 0u && mm > mega_in) {
            hiz[hiz_params.off_mega + midx] = mm;
        }
    }`);

        const sgBinCullCode = () => 'enable subgroups;\n' + binCull
            .replace(blockRe('BC_LID'), '@builtin(subgroup_invocation_id) lid: u32,')
            .replace(blockRe('BC_HIZ_TEST'), `var alive = true;
        if (sw >= 3u || sh >= 3u) {
            let mx0 = sx0 >> 2u;
            let mx1 = sx1 >> 2u;
            let my0 = sy0 >> 2u;
            let my1 = sy1 >> 2u;
            let mwn = mx1 - mx0 + 1u;
            let mcnt = mwn * (my1 - my0 + 1u);
            let inv_mwn = 1.0 / f32(mwn);
            var m_open = false;
            for (var i = lid; i < mcnt; i += 32u) {
                let dy = u32((f32(i) + 0.5) * inv_mwn);
                let dx = i - dy * mwn;
                if (hiz[hiz_params.off_mega + (my0 + dy) * hiz_params.mega_w + (mx0 + dx)] <= box_key) {
                    m_open = true;
                    break;
                }
            }
            alive = subgroupAny(m_open);
        }

        if (scnt <= 128u) {
            var osx0 = sx1 + 1u;
            var osx1 = 0u;
            var osy0 = sy1 + 1u;
            var osy1 = 0u;
            if (alive) {
                let inv_sw = 1.0 / f32(sw);
                for (var i = lid; i < scnt; i += 32u) {
                    let dy = u32((f32(i) + 0.5) * inv_sw);
                    let dx = i - dy * sw;
                    let sx = sx0 + dx;
                    let sy = sy0 + dy;
                    if (hiz[hiz_params.off_super + sy * hiz_params.super_w + sx] <= box_key) {
                        osx0 = min(osx0, sx);
                        osx1 = max(osx1, sx);
                        osy0 = min(osy0, sy);
                        osy1 = max(osy1, sy);
                    }
                }
            }
            let r_osx0 = subgroupMin(osx0);
            let r_osx1 = subgroupMax(osx1);
            let r_osy0 = subgroupMin(osy0);
            let r_osy1 = subgroupMax(osy1);
            if (alive) {
                if (r_osx0 > sx1) {
                    alive = false;
                } else {
                    cx0 = max(cx0, r_osx0 << 2u);
                    cx1 = min(cx1, (r_osx1 << 2u) + 3u);
                    cy0 = max(cy0, r_osy0 << 2u);
                    cy1 = min(cy1, (r_osy1 << 2u) + 3u);
                }
            }
        }

        let nx = cx1 - cx0 + 1u;
        let ny = cy1 - cy0 + 1u;
        let n_tiles = nx * ny;
        var open = false;
        var cone: ConeCtx;
        var inv_nx = 0.0;
        if (alive) {
            if (n_tiles > 1024u) {
                open = true;
            } else {
                cone = make_cone(lo, hi, zmin, r, fx, fy, inv_w2, inv_h2);
                inv_nx = 1.0 / f32(nx);
                if (lid < n_tiles) {
                    let dy = u32((f32(lid) + 0.5) * inv_nx);
                    let dx = lid - dy * nx;
                    open = tile_open(cx0 + dx, cy0 + dy, box_key, cone);
                }
            }
        }
        let hit0 = subgroupAny(open);
        if (max_tiles > 32u) {
            if (alive && !hit0 && n_tiles > 32u && n_tiles <= 1024u) {
                for (var ti = lid + 32u; ti < n_tiles; ti += 32u) {
                    let dy = u32((f32(ti) + 0.5) * inv_nx);
                    let dx = ti - dy * nx;
                    if (tile_open(cx0 + dx, cy0 + dy, box_key, cone)) {
                        open = true;
                        break;
                    }
                }
            }
            let hit1 = subgroupAny(open);
            keep = hit0 || hit1;
        } else {
            keep = hit0;
        }`)
            .replace(blockRe('BC_EMIT'), `let n_sub = min((ab.z - ab.y + 255u) >> 8u, MAX_SUB_CHUNKS);
    let is_elect = subgroupElect();
    var base_slot = 0u;
    if (keep && is_elect) {
        base_slot = atomicAdd(&survive_count[0], n_sub);
        if (depth_bucket_count > 1u) {
            if (count_bucket_chunks) {
                atomicAdd(&bucket_cnts[bucket], n_sub);
            }
            atomicAdd(&bucket_cnts[depth_bucket_count + bucket], min(ab.z - ab.y, n_sub << 8u));
        }
    }
    let slot0 = subgroupBroadcastFirst(base_slot);
    if (keep) {
        let b_shift = select(0u, bucket << 27u, depth_bucket_count > 1u);
        for (var j = lid; j < n_sub; j += 32u) {
            let slot = 1u + slot0 + j;
            let s0 = ab.y + (j << 8u);
            if (slot < arrayLength(&surviving)) {
                surviving[slot] = vec2<u32>(s0, min(s0 + 256u, ab.z) | b_shift);
            }
        }
    }`);
        const compileBinCull = (code) => (label) => {
            const mod = createModule(label, code);
            return Promise.all((sg32 ? [0, 1] : [0]).map((count_bucket_chunks) => compute(
                `${label}${count_bucket_chunks ? ' sort' : ''}`, mod, 'bin_cull',
                { ...bucketConstants, count_bucket_chunks }, binCullPipelineLayout,
            )));
        };
        const sgBucketSortCode = () => 'enable subgroups;\n' + hiZBuild
            .replace(blockRe('BS_BUILTIN'), '@builtin(subgroup_invocation_id) sg_lid: u32,')
            .replace(blockRe('BS_SCATTER_BODY'), `for (var base = 0u; base < n; base += 256u) {
            let i = base + lid;
            let valid = i < n;
            var s = vec2<u32>(0u);
            var b = 0xFFFFFFFFu;
            if (valid) {
                s = surviving_out[1u + i];
                b = s.y >> 27u;
            }
            let b0 = subgroupMin(b);
            let m0 = valid && (b == b0);
            let mask0 = subgroupBallot(m0).x;
            let cnt0 = countOneBits(mask0);
            let rank0 = countOneBits(mask0 & ((1u << sg_lid) - 1u));
            var base0_raw = 0u;
            if (subgroupElect() && cnt0 > 0u) {
                base0_raw = atomicAdd(&wg_bs_chunk_cur[b0], cnt0);
            }
            let dst0 = subgroupBroadcastFirst(base0_raw) + rank0;
            if (m0 && dst0 < cap) {
                bs_surv_out[1u + dst0] = s;
            }
            let rem1 = valid && !m0;
            let b1 = subgroupMin(select(0xFFFFFFFFu, b, rem1));
            let m1 = rem1 && (b == b1);
            let mask1 = subgroupBallot(m1).x;
            let cnt1 = countOneBits(mask1);
            let rank1 = countOneBits(mask1 & ((1u << sg_lid) - 1u));
            var base1_raw = 0u;
            if (subgroupElect() && cnt1 > 0u) {
                base1_raw = atomicAdd(&wg_bs_chunk_cur[b1], cnt1);
            }
            let dst1 = subgroupBroadcastFirst(base1_raw) + rank1;
            if (m1 && dst1 < cap) {
                bs_surv_out[1u + dst1] = s;
            }
            if (rem1 && !m1) {
                let dst = atomicAdd(&wg_bs_chunk_cur[b], 1u);
                if (dst < cap) {
                    bs_surv_out[1u + dst] = s;
                }
            }
        }`);

        const sceneModule = createModule('scene', sceneSdf, scene);
        const duckModule = createModule('duck', duck);
        const hiZBuildModule = createModule('hiZBuild', hiZBuild);
        const sphereMarkModule = createModule('sphere', sphere, ...splatFns);

        [
            [this.prepareFluidPipeline, this.prepareParticlesPipeline],
            this.spherePipeline,
            this.buildCoarsePipeline,
            [this.binCullPipeline, this.binCullSortPipeline],
            this.bucketSortPipeline,
            this.finalizeBucketsPipeline,
            this.probeCamWaterPipeline,
            this.markBinsPipeline,
            this.bakeStaticCoverPipeline,
            this.finalizeCandPipeline,
            this.bakeFoamLutPipeline,
            this.scenePipeline,
            this.blitPipeline,
            this.duckPipeline,
            this.duckRestorePipeline,
        ] = await Promise.all([
            compileFirst(device, [
                ...(gpuCaps.subgroups ? [['spherePrepare_sg', compilePrepare(sgPrepareCode())]] : []),
                ['spherePrepare', compilePrepare(spherePrepare)],
            ]),
            compileFirst(device, [
                ...(gpuCaps.f16 ? [['sphere_f16', compileSphere(f16SphereCode())]] : []),
                ['sphere', compileSphere(sphere)],
            ]),
            compileFirst(device, [
                ...(gpuCaps.subgroupsScan256 ? [['hiZBuild_sg', (label) => compute(label, createModule(label, sgHiZCode()), 'build_coarse')]] : []),
                ['hiZBuild', (label) => compute(label, hiZBuildModule, 'build_coarse')],
            ]),
            compileFirst(device, [
                ...(sg32 ? [['binCull_sg', compileBinCull(sgBinCullCode())]] : []),
                ['binCull', compileBinCull(binCull)],
            ]),
            compileFirst(device, [
                ...(sg32 ? [['bucketSort_sg', (label) => compute(label, createModule(label, sgBucketSortCode()), 'bucket_sort_bins', bucketConstants)]] : []),
                ...(sg32 ? [['bucketSort', (label) => compute(label, hiZBuildModule, 'bucket_sort_bins', bucketConstants)]] : []),
                ['no bucket sort', async () => null],
            ]),
            compute('finalize depth buckets pipeline', hiZBuildModule, 'finalize_buckets', bucketConstants),
            compute('probe camera water pipeline', hiZBuildModule, 'probe_cam_water', { ...boxConstants, inv_rest_mass_fp: 1.0 / REST_DENSITY }),
            compute('sphere mark surviving bins pipeline', sphereMarkModule, 'mark_bins', submergeConstants),
            compute('bake static cover pipeline', hiZBuildModule, 'bake_static_cover'),
            compute('finalize cand args pipeline', hiZBuildModule, 'finalize_cand_args'),
            compute('bake foam LUT pipeline', hiZBuildModule, 'bake_foam_lut'),
            draw('cached deck + wood planks pipeline', pipelineLayout(sceneLayout), sceneModule, 'vs_scene', 'fs_opaque', { depthCompare: 'always' }),
            draw('static scene color+depth blit pipeline', pipelineLayout(this.blitLayout), sceneModule, 'vs', 'fs_blit', { depthCompare: 'always' }),
            draw('local-space rubber ducks pipeline', pipelineLayout(this.duckLayout), duckModule, 'vs', 'fs', { depthCompare: 'greater', cullMode: 'front' }),
            draw('dirty duck restore pipeline', pipelineLayout(this.duckRestoreLayout), duckModule, 'vs_restore', 'fs_restore', { depthCompare: 'always', cullMode: 'front' }),
        ]);

        // Bake 512x512 tileable foam noise LUT into staging texture, copy to pure TEXTURE_BINDING for lossless compression
        this._bakeFoamLut = () => {
            this.foamNoiseTex = this._texture('ssfr tileable foam LUT', 512, 512, 'rgba8unorm', GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST);
            this.foamNoiseView = this.foamNoiseTex.createView();
            const tempLutTex = this._texture('ssfr tileable foam LUT staging', 512, 512, 'rgba8unorm', GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC);
            const lutBG = this._bindGroup(this.bakeFoamLutPipeline.getBindGroupLayout(0), { 6: tempLutTex.createView() });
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
        };

        this._loadFluid = async () => {
            const pause = () => this.wantMode === 'fluid'
                ? Promise.resolve()
                : new Promise((r) => {
                    const done = () => { this._wakeFluid = null; r(); };
                    const id = (window.requestIdleCallback ?? setTimeout)(done, { timeout: 200 });
                    this._wakeFluid = () => { (window.cancelIdleCallback ?? clearTimeout)(id); done(); };
                });
            const [ssfr, ssfrSmooth, prepareFluid] = await Promise.all([
                loadShader('render/ssfr'), loadShader('render/ssfrSmooth'),
                sg32 ? loadShader('render/spherePrepareFluid') : null,
            ]);
            if (this.disposed) return;
            const smoothTask = () => compileFirst(device, [
                ...(gpuCaps.subgroupsScan256 && gpuCaps.sgMin >= 32 ? [['ssfrSmooth_sg', compileSmooth(sgSmoothCode(ssfrSmooth))]] : []),
                ['ssfrSmooth', compileSmooth(ssfrSmooth)],
            ]);
            const prepTask = () => compileFirst(device, [
                ...(sg32 ? [['spherePrepareFluid', compilePrepareFluid(prepareFluid)]] : []),
                ['one-pass fluid prepare', async () => []],
            ]);
            const ssfrTask = () => compileFirst(device, [
                ...(gpuCaps.f16 ? [['ssfr_f16', compileSsfr(f16SsfrCode(ssfr))]] : []),
                ['ssfr', compileSsfr(ssfr)],
            ]);
            let smoothP, prepP, ssfrP;
            if (this.wantMode === 'fluid') {
                [smoothP, prepP, ssfrP] = await Promise.all([smoothTask(), prepTask(), ssfrTask()]);
            } else {
                await pause();
                smoothP = await smoothTask();
                await pause();
                prepP = await prepTask();
                await pause();
                ssfrP = await ssfrTask();
                await pause();
            }
            if (this.disposed) return;
            [this.smoothClassifyPipeline, this.smoothH2Pipeline, this.smoothV2Pipeline, this.smoothFinalizePipeline, this.smoothHV1Pipeline] = smoothP;
            [this.prepareCoarseFluidPipeline, this.prepareFineFluidPipeline] = prepP;
            [this.fluidDepthPipeline, this.fluidCompositePipeline, this.compositeAboveTilePipeline, this.bgCopyPipeline] = ssfrP;
            this._bakeFoamLut();
            this.smoothFinalizeBG = this._bindGroup(this.smoothFinalizePipeline.getBindGroupLayout(0), {
                7: this.smoothTileIndirectBuf, 15: this.camWaterBuffer, 16: this.smoothCompArgsBuf,
            });
            this.fluidInitialized = true;
            this._rebuildCullBindGroups();
            if (this.hiZPyramidBuffer) this._rebuildHiZBindGroups();
        };

        this._rebuildCullBindGroups();

        this.sceneBindGroup = this._bindGroup(sceneLayout, {
            0: this.renderUniformBuffer, 1: this.blockBuffer,
        });
        this.sphereBindGroup = this._bindGroup(this.sphereLayout, {
            1: this.renderUniformBuffer,
        });
        this._rebuildParticleRenderBindGroups();

        // Hoisted reusable pass descriptors (zero per-frame JS allocations)
        this._cachePassDesc = {
            colorAttachments: [{ view: null, clearValue: this.clearColor, loadOp: 'clear', storeOp: 'store' }],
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
        this._fluidDepthPassDesc = {
            colorAttachments: [{ view: null, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: null, depthClearValue: 0.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        };
        this._compositePassDesc = {
            colorAttachments: [{ view: null, clearValue: this.clearColor, loadOp: 'clear', storeOp: 'store' }],
        };

        if (this.renderMode === 'fluid') await this.ensureFluid();
        this.allocateTargets(this.canvas.width, this.canvas.height);
    }

    ensureFluid() {
        if (this.fluidInitialized) return Promise.resolve();
        return this.fluidReady ??= this._loadFluid().catch((e) => { this.fluidReady = null; throw e; });
    }

    setRenderMode(mode, onReady) {
        const next = mode === 'fluid' ? 'fluid' : 'particles';
        this.wantMode = next;
        if (next === 'fluid') this._wakeFluid?.();
        if (next === 'fluid' && !this.fluidInitialized) {
            this.modeReady = this.ensureFluid().then(
                () => { if (this.wantMode === 'fluid') { this.setRenderMode('fluid'); onReady?.(); } },
                (e) => { if (this.wantMode === 'fluid') { this.wantMode = this.renderMode; onReady?.(e); } },
            );
            return;
        }
        if (next === this.renderMode) return;
        this.renderMode = next;
        this.bgCacheValid = false;
        this.invalidateCull();
        if (next === 'fluid') {
            this._destroyParticlesDepth();
            this.allocateFluidTargets(this.texW, this.texH);
        } else {
            this.destroyFluidTargets();
            this._allocateParticlesDepth(this.texW, this.texH);
        }
    }

    setFastSmooth(on) {
        this.fastSmooth = !!on;
    }

    // [n, 0] header + (start, end) per surviving <= 256-particle sub-chunk
    // Exact upper bound: sum ceil(c_i / 256) <= floor(particleCapacity / 256) + maxActiveBins
    _createChunkBuffers() {
        const chunkBytes = 8 * (1 + Math.floor(this.particleCapacity / 256) + this.maxActiveBins);
        this.survivingBuffer = this._buffer('surviving bin sub-chunks buffer', chunkBytes, GPUBufferUsage.STORAGE);
        this.survSortedBuffer = this.sg32 ? this._buffer('depth-bucketed surviving sub-chunks buffer', chunkBytes, GPUBufferUsage.STORAGE) : null;
        const visBytes = 4 * Math.ceil(this.particleCapacity / 32);
        this.visBitsBufs = [0, 1, 2].map((i) => this._buffer(`visibility bitset ${i}`, visBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
        this.visIdx = 0;
        this.visMarkIdx = 0;
        this.visValid = false;
    }

    _rebuildCullBindGroups() {
        this.probeCamWaterBindGroup = this._bindGroup(this.probeCamWaterPipeline.getBindGroupLayout(0), {
            0: this.renderUniformBuffer, 10: this.cellMassBuffer, 11: this.camWaterBuffer,
        });
        this.finalizeBucketsBindGroup = this._bindGroup(this.finalizeBucketsPipeline.getBindGroupLayout(0), {
            12: this.survCountBuffer, 13: this.survivingBuffer, 14: this.survArgsBuffer,
            20: this.bucketCountsBuffer, 22: this.bucketArgsBuffer, 23: this.cullParamsBuffer,
        });
        if (this.prepareCoarseFluidPipeline && this.survSortedBuffer) {
            this.finalizeCandBindGroup = this._bindGroup(this.finalizeCandPipeline.getBindGroupLayout(0), {
                12: this.candCountBuffer, 13: this.rectBuffer, 14: this.candArgsBuffer,
                21: this.survSortedBuffer,
            });
        }
        if (this.bucketSortPipeline && this.survSortedBuffer) {
            this.bucketSortBindGroup = this._bindGroup(this.bucketSortPipeline.getBindGroupLayout(0), {
                12: this.survCountBuffer, 13: this.survivingBuffer, 14: this.survArgsBuffer,
                20: this.bucketCountsBuffer, 21: this.survSortedBuffer, 22: this.bucketArgsBuffer,
                23: this.cullParamsBuffer,
            });
        }
    }

    _rebuildDuckBindGroup() {
        if (!this.cachedDepthView) return;
        this.duckBindGroup = this._bindGroup(this.duckLayout, {
            0: this.renderUniformBuffer, 1: this.duckBuffer, 2: this.cachedDepthView,
        });
    }

    _rebuildDuckRestoreBindGroup() {
        if (!this.cachedDepthView || !this.cachedColorView || !this.prevDuckBuffer) return;
        this.duckRestoreBindGroup = this._bindGroup(this.duckRestoreLayout, {
            0: this.renderUniformBuffer, 1: this.prevDuckBuffer, 2: this.cachedDepthView,
            3: this.cachedColorView,
        });
    }

    setDuckBuffer(newDuckBuffer) {
        this.duckBuffer = newDuckBuffer;
        this.bgCacheValid = false;
        this._rebuildDuckBindGroup();
    }

    _rebuildParticleRenderBindGroups() {
        this.ssfrSplatBindGroups = [0, 1].map((idx) => this._bindGroup(this.ssfrSplatLayout, {
            0: this.renderUniformBuffer, 13: this.posBufs[idx],
        }));
    }

    // Called after the simulator grew its particle capacity
    setParticleBuffers() {
        const old = [this.survivingBuffer, ...(this.survSortedBuffer ? [this.survSortedBuffer] : []), ...this.visBitsBufs];
        this._readSimulatorBuffers();
        this._createChunkBuffers();
        this._rebuildCullBindGroups();
        this._rebuildParticleRenderBindGroups();
        this._rebuildHiZBindGroups();
        if (this.fluidTargetsAllocated) this._rebuildCompositeBindGroups();
        this.lastCullPosIdx = 0;
        this.invalidateCull();
        this.device.queue.onSubmittedWorkDone().then(() => {
            for (const b of old) b.destroy();
        }).catch(() => {});
    }

    invalidateCull() {
        this.cullValid = false;
        this.visValid = false;
    }

    invalidateDucks() {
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
        this.fluidTargetsAllocated = false;
        this.bgCacheValid = false;
    }

    allocateFluidTargets(w, h) {
        this.destroyFluidTargets();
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
        this.device.queue.writeBuffer(this.smoothParamsBuf, 0, sp);

        const renderUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
        const storageUsage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
        this.bgColorTex = this._texture('ssfr offscreen bg color', w, h, this.presentationFormat, renderUsage);
        this.bgDepthZTex = this._texture('ssfr offscreen bg depth (depth32f)', w, h, 'depth32float', renderUsage);
        this.fluidZTex = this._texture('ssfr fluid hardware depth', w, h, 'depth32float', renderUsage);
        this.fluidDepthA = this._texture('ssfr fluid linear depth A', w, h, 'r32float', storageUsage);
        this.fluidDepthB = this._texture('ssfr fluid linear depth B', w, h, 'r32float', storageUsage);
        this.fluidSpeedA = this._texture('ssfr fluid speed A', w, h, 'r8unorm', renderUsage);
        const speedBufBytes = Math.max(4, speedRowWords * Math.ceil(h / 2) * 4);
        this.fluidSpeedBufB = this._buffer('ssfr fluid speed packed buffer B', speedBufBytes, GPUBufferUsage.STORAGE);
        this.fluidSpeedBufA = this._buffer('ssfr fluid speed packed buffer A', speedBufBytes, GPUBufferUsage.STORAGE);
        const tileBufBytes = Math.max(4, numTiles * 4);
        this.smoothTileMaskBuf = this._buffer('ssfr smooth tile mask buffer', tileBufBytes, GPUBufferUsage.STORAGE);
        this.smoothActiveTilesBuf = this._buffer('ssfr smooth active tiles buffer', tileBufBytes, GPUBufferUsage.STORAGE);
        this.bgColorView = this.bgColorTex.createView();
        this.bgDepthZView = this.bgDepthZTex.createView();
        this.fluidZView = this.fluidZTex.createView();
        this.fluidDepthAView = this.fluidDepthA.createView();
        this.fluidDepthBView = this.fluidDepthB.createView();
        this.fluidSpeedAView = this.fluidSpeedA.createView();

        const bgDepthViews = [this.cachedDepthView, this.bgDepthZView];
        this.smoothClassifyBG = bgDepthViews.map((bgDepthView) => this._bindGroup(this.smoothClassifyPipeline.getBindGroupLayout(0), {
            0: this.renderUniformBuffer, 1: this.smoothParamsBuf, 5: this.smoothTileMaskBuf,
            6: this.smoothActiveTilesBuf, 7: this.smoothTileIndirectBuf, 13: this.fluidZView,
            14: bgDepthView, 17: this.nearestSampler,
        }));
        this.smoothH2BG = bgDepthViews.map((bgDepthView) => this._bindGroup(this.smoothH2Pipeline.getBindGroupLayout(0), {
            0: this.renderUniformBuffer, 1: this.smoothParamsBuf, 3: this.fluidSpeedAView,
            4: this.fluidDepthBView, 9: this.smoothActiveTilesBuf, 11: this.fluidSpeedBufB,
            12: this.smoothTileIndirectBuf, 13: this.fluidZView, 14: bgDepthView,
        }));
        this.smoothV2BG = this._bindGroup(this.smoothV2Pipeline.getBindGroupLayout(0), {
            0: this.renderUniformBuffer, 1: this.smoothParamsBuf, 2: this.fluidDepthBView,
            4: this.fluidDepthAView, 8: this.smoothTileMaskBuf, 9: this.smoothActiveTilesBuf,
            10: this.fluidSpeedBufB, 11: this.fluidSpeedBufA, 12: this.smoothTileIndirectBuf,
        });
        this.smoothHV1BG = this._bindGroup(this.smoothHV1Pipeline.getBindGroupLayout(0), {
            0: this.renderUniformBuffer, 1: this.smoothParamsBuf, 2: this.fluidDepthAView,
            4: this.fluidDepthBView, 8: this.smoothTileMaskBuf, 9: this.smoothActiveTilesBuf,
            12: this.smoothTileIndirectBuf,
        });

        this._bgDucksPassDesc.colorAttachments[0].view = this.bgColorView;
        this._bgDucksPassDesc.depthStencilAttachment.view = this.bgDepthZView;
        this._bgDucksPassDescLoad.colorAttachments[0].view = this.bgColorView;
        this._bgDucksPassDescLoad.depthStencilAttachment.view = this.bgDepthZView;
        this._fluidDepthPassDesc.colorAttachments[0].view = this.fluidSpeedAView;
        this._fluidDepthPassDesc.depthStencilAttachment.view = this.fluidZView;
        this._mainPassDesc.depthStencilAttachment.view = this.fluidZView;
        this.fluidTargetsAllocated = true;
        this.bgCacheValid = false;
        this._rebuildCompositeBindGroups();
    }

    _rebuildCompositeBindGroups() {
        const bgPairs = [
            [this.cachedColorView, this.cachedDepthView],
            [this.bgColorView, this.bgDepthZView],
        ];
        const makeCompositeBG = (depthView, bgColorView, bgDepthView) => this._bindGroup(this.ssfrCompositeLayout, {
            0: this.renderUniformBuffer, 1: depthView, 2: this.smoothTileMaskBuf,
            3: bgColorView, 4: bgDepthView, 5: this.cellMassBuffer,
            6: this.linearSampler, 7: this.foamNoiseView, 8: this.repeatSampler,
            9: this.camWaterBuffer, 11: this.fluidSpeedBufA, 12: this.smoothParamsBuf,
            14: this.smoothActiveTilesBuf,
        });
        this.ssfrCompositeBindGroupFast = bgPairs.map(([c, d]) => makeCompositeBG(this.fluidDepthAView, c, d));
        this.ssfrCompositeBindGroupFull = bgPairs.map(([c, d]) => makeCompositeBG(this.fluidDepthBView, c, d));
    }

    _rebuildHiZBindGroups() {
        this.markBinsBindGroups = [0, 1].map((idx) => [0, 1, 2].map((vi) => this._bindGroup(this.markBinsPipeline.getBindGroupLayout(0), {
            0: this.posBufs[idx], 1: this.renderUniformBuffer, 2: this.cullParamsBuffer,
            3: this.hiZPyramidBuffer, 7: this.camWaterBuffer,
            8: this.cellMassBuffer, 9: this.hiZParamsBuffer, 10: this.visBitsBufs[vi],
            11: this.staticCoverBuffer,
        })));
        this.buildCoarseBindGroup = this._bindGroup(this.buildCoarsePipeline.getBindGroupLayout(0), {
            2: this.staticCoverBuffer, 3: this.hiZPyramidBuffer, 7: this.hiZParamsBuffer,
        });
        this.binCullBindGroup = this._bindGroup(this.binCullBindGroupLayout, {
            0: this.renderUniformBuffer, 1: this.camWaterBuffer, 2: this.activeBinsBuffer,
            3: this.renderBinBoundsBuffer, 4: this.hiZPyramidBuffer, 5: this.b6IndirectBuffer,
            6: this.survivingBuffer, 7: this.survCountBuffer, 8: this.hiZParamsBuffer,
            12: this.bucketCountsBuffer,
        });
        // Zero-VRAM aliasing: write VisibleInstance into the stale ping-pong posBufs[idx ^ 1]
        this.prepareBindGroups = [0, 1].map((idx) => [0, 1].map((vi) => this._bindGroup(this.prepareBindGroupLayout, {
            0: this.posBufs[idx], 1: this.renderUniformBuffer, 2: this.cullParamsBuffer,
            3: this.hiZPyramidBuffer, 4: this.posBufs[idx ^ 1], 6: this.survivingBuffer,
            7: this.rectBuffer, 8: this.hiZParamsBuffer, 9: this.camWaterBuffer,
            10: this.cellMassBuffer, 11: this.visBitsBufs[vi], 12: this.bucketArgsBuffer,
        })));
        if (this.prepareCoarseFluidPipeline) {
            this.prepareCoarseFluidBGs = [0, 1].map((idx) => this._bindGroup(this.prepareCoarseFluidPipeline.getBindGroupLayout(0), {
                0: this.posBufs[idx], 1: this.renderUniformBuffer, 2: this.cullParamsBuffer,
                3: this.hiZPyramidBuffer, 6: this.survSortedBuffer, 7: this.rectBuffer,
                8: this.hiZParamsBuffer, 9: this.camWaterBuffer, 10: this.cellMassBuffer,
                12: this.candCountBuffer,
            }));
            this.prepareFineFluidBGs = [0, 1].map((idx) => [0, 1].map((vi) => this._bindGroup(this.prepareFineFluidPipeline.getBindGroupLayout(0), {
                1: this.renderUniformBuffer,
                3: this.hiZPyramidBuffer, 4: this.posBufs[idx ^ 1], 7: this.rectBuffer,
                8: this.hiZParamsBuffer, 11: this.visBitsBufs[vi], 12: this.candCountBuffer,
                13: this.bucketArgsBuffer,
            })));
        }
    }

    _updateHiZLayout(w, h) {
        const hizScale = (w > 2048 || h > 1400) && w >= 64 && h >= 64 ? 2 : 1;
        const hw = Math.ceil(w / hizScale);
        const hh = Math.ceil(h / hizScale);
        const padW = Math.max(64, Math.ceil(hw / 64) * 64);
        const padH = Math.max(64, Math.ceil(hh / 64) * 64);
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
        const fmin2Count = fmin2W * fmin2H;
        const totalWords = offFmin2 + fmin2Count + megaCount;
        const totalBytes = totalWords * 4;
        const staticBytes = (fmin2Count + 4 * megaCount) * 4;

        const limit = Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize);
        if (totalBytes > limit) {
            throw new Error(`Hi-Z pyramid (${totalBytes} B for ${w}x${h}) exceeds device storage buffer limit (${limit} B).`);
        }

        const p = this.hiZParamsData;
        p[0] = hw;
        p[1] = hh;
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
            this.hiZPyramidBuffer = this._buffer('unified hi-z pyramid buffer', totalBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
            this.staticCoverBuffer = this._buffer('static scene fmin2 cover buffer', staticBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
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
        this.depthTex = this._texture('particles transient depth buffer', w, h, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT | this.gpuCaps.transientAttachment);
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

        const renderUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
        this.cachedColorTex = this._texture('cached scene color', w, h, this.presentationFormat, renderUsage);
        this.cachedDepthTex = this._texture('cached scene depth', w, h, 'depth32float', renderUsage);

        this.cachedColorView = this.cachedColorTex.createView();
        this.cachedDepthView = this.cachedDepthTex.createView();

        this.blitBindGroup = this._bindGroup(this.blitLayout, {
            0: this.cachedColorView, 1: this.cachedDepthView,
        });
        this.bakeStaticCoverBindGroup = this._bindGroup(this.bakeStaticCoverPipeline.getBindGroupLayout(0), {
            0: this.renderUniformBuffer, 1: this.cachedDepthView, 2: this.staticCoverBuffer,
            7: this.hiZParamsBuffer,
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

    // Bake cached static scene + staticCoverBuffer BEFORE simulator/cull when camera, slope, or planks changed!
    prepareSceneCache(commandEncoder, sceneDirty) {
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
            this.bgCacheValid = false;
        }
    }

    // Hoisted into the simulator's single pre-pass blit batch!
    prepareCull(commandEncoder, numParticles, willSort = false, cameraChanged = false) {
        const d = this.cullParamsData;
        const markAll = !this.visValid || cameraChanged;
        const visCtrl = (markAll ? 1 : 0) | ((this.visFrame & 15) << 1);
        if (d[0] !== numParticles || d[1] !== visCtrl) {
            d[0] = numParticles;
            d[1] = visCtrl;
            this.device.queue.writeBuffer(this.cullParamsBuffer, 0, d);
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
            if (this.renderMode === 'fluid' && this.prepareCoarseFluidPipeline && this.texW <= 4096 && this.texH <= 4096) {
                commandEncoder.clearBuffer(this.candCountBuffer, 0, 4);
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

    // Appended directly into the simulator's single mega compute pass
    appendCull(computePass, numParticles, posIdx, commandEncoder = null, profiler = null) {
        if (numParticles <= 0) return computePass;
        if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_mark');
        computePass.setPipeline(this.markBinsPipeline);
        computePass.setBindGroup(0, this.markBinsBindGroups[posIdx][this.visMarkIdx]);
        const markBlocks = Math.ceil(numParticles / 1024);
        computePass.dispatchWorkgroups(Math.min(markBlocks, 32768), Math.ceil(markBlocks / 32768), 1);
        if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_hiz');
        computePass.setPipeline(this.buildCoarsePipeline);
        computePass.setBindGroup(0, this.buildCoarseBindGroup);
        computePass.dispatchWorkgroups(this.hiZMegaW, this.hiZMegaH, 1);
        const useTwoStageFluid = this.renderMode === 'fluid' && !!this.prepareCoarseFluidPipeline && this.binCullSortPipeline && this.bucketSortPipeline && this.survSortedBuffer && this.texW <= 4096 && this.texH <= 4096;
        if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_bin');
        computePass.setPipeline(useTwoStageFluid ? this.binCullSortPipeline : this.binCullPipeline);
        computePass.setBindGroup(0, this.binCullBindGroup);
        computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);
        if (useTwoStageFluid) {
            computePass.setPipeline(this.bucketSortPipeline);
            computePass.setBindGroup(0, this.bucketSortBindGroup);
            computePass.dispatchWorkgroups(1);
            if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_prepare_coarse');
            computePass.setPipeline(this.prepareCoarseFluidPipeline);
            computePass.setBindGroup(0, this.prepareCoarseFluidBGs[posIdx]);
            computePass.dispatchWorkgroupsIndirect(this.survArgsBuffer, 0);
            computePass.setPipeline(this.finalizeCandPipeline);
            computePass.setBindGroup(0, this.finalizeCandBindGroup);
            computePass.dispatchWorkgroups(1);
            if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_prepare_fine');
            computePass.setPipeline(this.prepareFineFluidPipeline);
            computePass.setBindGroup(0, this.prepareFineFluidBGs[posIdx][this.visIdx ^ 1]);
            computePass.dispatchWorkgroupsIndirect(this.candArgsBuffer, 0);
            computePass.setPipeline(this.prepareFluidPipeline);
            computePass.setBindGroup(0, this.prepareBindGroups[posIdx][this.visIdx ^ 1]);
            computePass.dispatchWorkgroupsIndirect(this.candArgsBuffer, 16);
        } else {
            computePass.setPipeline(this.finalizeBucketsPipeline);
            computePass.setBindGroup(0, this.finalizeBucketsBindGroup);
            computePass.dispatchWorkgroups(1);
            if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, 'cull_prepare');
            computePass.setPipeline(this.renderMode === 'fluid' ? this.prepareFluidPipeline : this.prepareParticlesPipeline);
            computePass.setBindGroup(0, this.prepareBindGroups[posIdx][this.visIdx ^ 1]);
            computePass.dispatchWorkgroupsIndirect(this.survArgsBuffer, 0);
        }
        this.visIdx ^= 1;
        this.visValid = true;
        this.lastCullPosIdx = posIdx;
        this.cullValid = true;
        return computePass;
    }

    // Standalone cull pass used only when paused and camera/canvas changed
    executeCullStandalone(commandEncoder, numParticles, posIdx, cameraChanged) {
        if (numParticles <= 0) return;
        this.prepareCull(commandEncoder, numParticles, false, cameraChanged);
        const pass = commandEncoder.beginComputePass();
        this.appendCamWaterProbe(pass);
        this.appendCull(pass, numParticles, posIdx);
        pass.end();
    }

    _renderPassDesc(desc, profiler, label) {
        if (profiler) return profiler.withRenderTimestamps(desc, label);
        desc.timestampWrites = undefined;
        return desc;
    }

    executeRender(context, commandEncoder, numParticles, duckCount, profiler = null) {
        // --- Photorealistic Fluid Render Mode (SSFR) ---
        if (this.renderMode === 'fluid' && numParticles > 0) {
            const visBuf = this.posBufs[this.lastCullPosIdx ^ 1];

            const bgIdx = duckCount > 0 ? 1 : 0;

            // 1A. Offscreen BG + Ducks pass (skipped completely when duckCount === 0)
            if (duckCount > 0) {
                if (!this.prevDuckBuffer || this.prevDuckBuffer.size < this.duckBuffer.size) {
                    this.prevDuckBuffer?.destroy();
                    this.prevDuckBuffer = this._buffer('previous frame ducks buffer', this.duckBuffer.size, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
                    this._rebuildDuckRestoreBindGroup();
                    this.bgCacheValid = false;
                    this.prevDuckCount = 0;
                }
                const fullBlit = !this.bgCacheValid;
                const bgDesc = fullBlit ? this._bgDucksPassDesc : this._bgDucksPassDescLoad;
                const bgPass = commandEncoder.beginRenderPass(
                    this._renderPassDesc(bgDesc, profiler, 'render_bgDucks')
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

            commandEncoder.clearBuffer(this.smoothTileIndirectBuf, 0, 4);
            // 1B. Minimal-MRT 5 B/px Fluid Surface Depth + Speed Splat (r8unorm + depth32float)
            const depthPass = commandEncoder.beginRenderPass(
                this._renderPassDesc(this._fluidDepthPassDesc, profiler, 'render_fluidDepth')
            );
            depthPass.setPipeline(this.fluidDepthPipeline);
            depthPass.setBindGroup(0, this.ssfrSplatBindGroups[this.lastCullPosIdx]);
            depthPass.setVertexBuffer(0, visBuf);
            for (let b = 0; b < this.depthBuckets; b++) {
                depthPass.drawIndirect(this.bucketArgsBuffer, b * 16);
            }
            depthPass.end();

            // 3. Single-Pass Tiled Compute Narrow-Range Filter (classify -> H2 -> V2 -> fused H1+V1 when !fastSmooth)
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
                this._renderPassDesc(this._compositePassDesc, profiler, 'render_composite')
            );
            const compBG = (this.fastSmooth ? this.ssfrCompositeBindGroupFast : this.ssfrCompositeBindGroupFull)[bgIdx];
            compPass.setPipeline(this.bgCopyPipeline);
            compPass.setBindGroup(0, compBG);
            compPass.drawIndirect(this.smoothCompArgsBuf, 0);
            compPass.setPipeline(this.compositeAboveTilePipeline);
            compPass.drawIndirect(this.smoothCompArgsBuf, 16);
            compPass.setPipeline(this.fluidCompositePipeline);
            compPass.drawIndirect(this.smoothCompArgsBuf, 32);
            compPass.end();
            return;
        }

        // --- Fast Single-Pass Particles Render Mode ---
        const swapView = context.getCurrentTexture().createView();
        const attachment = this._mainPassDesc.colorAttachments[0];
        attachment.view = swapView;
        const pass = commandEncoder.beginRenderPass(
            this._renderPassDesc(this._mainPassDesc, profiler, 'render_particles')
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
            pass.setBindGroup(0, this.sphereBindGroup);
            pass.setVertexBuffer(0, this.posBufs[this.lastCullPosIdx ^ 1]);
            pass.setVertexBuffer(1, this.rectBuffer);
            for (let b = 0; b < this.depthBuckets; b++) {
                pass.drawIndirect(this.bucketArgsBuffer, b * 16);
            }
        }

        pass.end();
    }
}
