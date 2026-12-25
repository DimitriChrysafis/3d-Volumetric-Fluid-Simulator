import { Camera } from './camera.js?v=20261225b';
import { MLSMPMSimulator } from './mls-mpm/mls-mpm.js?v=20261225b';
import { FluidRenderer } from './render/fluidRender.js?v=20261225b';
import { renderUniformsValues, renderUniformsViews, numParticlesMax, loadShader, createAutoGovernor, isCameraMoving } from './common.js?v=20261225b';
import {
  BOX_WIDTH, BOX_HEIGHT, BOX_DEPTH,
  MAX_BLOCKS, INITIAL_DUCK_CAPACITY, BLOCK_STRIDE_FLOATS, DUCK_STRIDE_FLOATS,
  FLUME_CENTER_X, FLUME_HALF_W, FLUME_MID_Y, FLUME_MID_Z,
  MIN_SLOPE_DEG, MAX_SLOPE_DEG, DEFAULT_SLOPE_DEG, WATERFALL_BACK_WALL_H,
  RIVER_CONFIG, slopeTrig, waterfallLipY, fromFlumeLocalInto,
  createDefaultBlocks, createRandomTopDuck, createInitialDucks,
} from './scenes.js?v=20261216b';

const AUTO_LEVELS = [
  { scale: 1.0, fastSmooth: false },
  { scale: 1.0, fastSmooth: true },
  { scale: 0.85, fastSmooth: true },
  { scale: 0.75, fastSmooth: true },
  { scale: 0.625, fastSmooth: true },
  { scale: 0.50, fastSmooth: true },
];

function normalizeRenderScale(raw) {
  const s = String(raw ?? '').trim().toLowerCase();
  if (s === '1' || s === '1.0' || s === '1.0x') return '1.0x';
  if (s === '0.75' || s === '0.75x') return '0.75x';
  if (s === '0.5' || s === '0.5x') return '0.5x';
  return 'Auto';
}

function canvasLimits(device, gpuCaps) {
  const maxSingleBuf = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
  const maxDim = device.limits.maxTextureDimension2D || 8192;
  const isDesktopReal = !gpuCaps.isFallback && !gpuCaps.isMobile;
  const vramTier = (maxSingleBuf >= 1073741824 && gpuCaps.subgroups && gpuCaps.f16 && isDesktopReal)
    ? 'High'
    : (maxSingleBuf >= 268435456 && (gpuCaps.subgroups || gpuCaps.f16) && isDesktopReal ? 'Mid' : 'Compact');
  return { maxSingleBuf, maxDim, vramTier, isMobile: gpuCaps.isMobile, isPhone: gpuCaps.isPhone };
}

function computeCanvasBackingSize(canvas, limits, scaleMode, autoScale = 1.0) {
  const { maxSingleBuf, maxDim, isMobile, isPhone } = limits;
  const effDpr = Math.min(window.devicePixelRatio || 2.0, isPhone ? 1.5 : isMobile ? 2.0 : 3.0);
  const cssW = Math.max(1, canvas.clientWidth || window.innerWidth || 1);
  const cssH = Math.max(1, canvas.clientHeight || window.innerHeight || 1);
  const scale = scaleMode === '0.75x' ? 0.75 : (scaleMode === '0.5x' ? 0.5 : 1.0);
  let width = Math.max(1, Math.min(maxDim, Math.round(effDpr * scale * cssW)));
  let height = Math.max(1, Math.min(maxDim, Math.round(effDpr * scale * cssH)));
  const maxPixels = isPhone ? 800000 : (isMobile ? 1800000 : 0);
  if (maxPixels > 0 && width * height > maxPixels) {
    const s = Math.sqrt(maxPixels / (width * height));
    width = Math.max(1, Math.floor(width * s));
    height = Math.max(1, Math.floor(height * s));
  }
  if (scaleMode === 'Auto' && autoScale < 1.0) {
    width = Math.max(Math.min(width, 256), Math.round(width * autoScale));
    height = Math.max(Math.min(height, 256), Math.round(height * autoScale));
  }
  const hiZBudget = maxSingleBuf * 0.5;
  const hiZBytes = (w, h) => Math.max(64, Math.ceil(w / 64) * 64) * Math.max(64, Math.ceil(h / 64) * 64) * 5.4;
  if (hiZBytes(width, height) > hiZBudget) {
    const s = Math.sqrt(hiZBudget / hiZBytes(width, height));
    width = Math.max(1, Math.floor(width * s));
    height = Math.max(1, Math.floor(height * s));
    while (hiZBytes(width, height) > hiZBudget && (width > 64 || height > 64)) {
      width = Math.max(64, Math.floor(width * 0.96));
      height = Math.max(64, Math.floor(height * 0.96));
    }
  }
  return { width, height };
}

async function init(adapter) {
  const canvas = document.getElementById('fluidCanvas');
  const urlParams = new URLSearchParams(window.location.search);
  const allowSubgroups = urlParams.get('subgroups') !== '0';
  const allowF16 = urlParams.get('f16') !== '0';
  const profileEnabled = urlParams.get('profile') === '1';
  const sgMin = adapter.info?.subgroupMinSize ?? 0;
  const sgMax = adapter.info?.subgroupMaxSize ?? 0;
  const wgslLang = navigator.gpu.wgslLanguageFeatures;
  const wantSubgroups = allowSubgroups && adapter.features.has('subgroups');
  const wantSortSg = wantSubgroups && (wgslLang?.has('subgroup_id') ?? false) && sgMin >= 16 && sgMax >= sgMin && sgMax <= 128;
  const wantSg32 = wantSubgroups && sgMin === 32 && sgMax === 32;
  for (const name of [
    'mls-mpm/sceneSdf', 'mls-mpm/particlePos', wantSortSg ? 'mls-mpm/sortB6_subgroups' : 'mls-mpm/sortB6',
    'mls-mpm/clearGrid', 'mls-mpm/allocBricks', 'mls-mpm/p2g_1', 'mls-mpm/p2g_2', 'mls-mpm/updateGrid',
    'mls-mpm/g2p', 'mls-mpm/ducks', 'render/common', 'render/submerge', 'render/scene', 'render/duck',
    'render/sphere', 'render/spherePrepare', 'render/hiZBuild', 'render/binCull',
    ...(urlParams.get('mode') === 'fluid' ? ['render/ssfr', 'render/ssfrSmooth', ...(wantSg32 ? ['render/spherePrepareFluid'] : [])] : []),
  ]) loadShader(name).catch(() => {});

  const requiredFeatures = [];
  if (wantSubgroups) requiredFeatures.push('subgroups');
  if (allowF16 && adapter.features.has('shader-f16')) requiredFeatures.push('shader-f16');
  if (adapter.features.has('indirect-first-instance')) requiredFeatures.push('indirect-first-instance');
  if (profileEnabled && adapter.features.has('timestamp-query')) requiredFeatures.push('timestamp-query');

  const coreLimitDefaults = {
    maxBufferSize: 268435456,
    maxStorageBufferBindingSize: 134217728,
    maxStorageBuffersPerShaderStage: 8,
    maxStorageTexturesPerShaderStage: 4,
    maxComputeWorkgroupStorageSize: 16384,
  };
  const requiredLimits = {};
  for (const [key, defaultVal] of Object.entries(coreLimitDefaults)) {
    const adapterVal = adapter.limits[key];
    if (typeof adapterVal === 'number' && adapterVal > defaultVal) {
      requiredLimits[key] = key === 'maxComputeWorkgroupStorageSize' ? Math.min(adapterVal, 32768) : adapterVal;
    }
  }
  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits })
    .catch(() => adapter.requestDevice({ requiredLimits }))
    .catch(() => adapter.requestDevice())
    .catch(() => null);
  if (!device) throw new Error('Could not initialize the WebGPU device.');
  device.addEventListener('uncapturederror', (ev) => {
    const msg = ev.error?.message || String(ev.error);
    console.error('[WebGPU]', msg);
    window.__wgpuErrors = window.__wgpuErrors || [];
    if (window.__wgpuErrors.length < 6) window.__wgpuErrors.push(msg);
    if (typeof GPUOutOfMemoryError !== 'undefined' && ev.error instanceof GPUOutOfMemoryError) {
      device.__oom = true;
    }
  });

  const hasSubgroups = device.features.has('subgroups');
  const hasSubgroupId = hasSubgroups && (wgslLang?.has('subgroup_id') ?? false);
  const shortSide = Math.min(window.screen.width || window.innerWidth, window.screen.height || window.innerHeight);
  const isMobile = matchMedia('(pointer: coarse)').matches && shortSide <= 1100;
  const isPhone = isMobile && shortSide <= 540;
  const gpuCaps = {
    subgroups: hasSubgroups && sgMin >= 4 && sgMax >= sgMin && sgMax <= 128,
    subgroupsScan256: hasSubgroupId && sgMin >= 16 && sgMax >= sgMin && sgMax <= 128,
    f16: device.features.has('shader-f16'),
    timestampQuery: device.features.has('timestamp-query'),
    transientAttachment: 'TRANSIENT_ATTACHMENT' in GPUTextureUsage ? GPUTextureUsage.TRANSIENT_ATTACHMENT : 0,
    isFallback: !!(adapter.info?.isFallbackAdapter || adapter.isFallbackAdapter),
    isMobile,
    isPhone,
    sgMin,
    sgMax,
  };

  const context = canvas.getContext('webgpu');
  if (!context) throw new Error('WebGPU canvas context is unavailable.');

  const initialRenderScale = normalizeRenderScale(urlParams.get('scale'));
  const limits = canvasLimits(device, gpuCaps);
  const initSize = computeCanvasBackingSize(canvas, limits, initialRenderScale);
  canvas.width = initSize.width;
  canvas.height = initSize.height;

  const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format: presentationFormat, alphaMode: 'opaque' });

  return { canvas, device, presentationFormat, context, gpuCaps, limits, urlParams, profileEnabled, initialRenderScale };
}

// Reusable scratch buffers for zero-GC raycasting
const _rayRo = [0, 0, 0];
const _rayRd = [0, 0, 0];
const _planeOut = { x: 0, s: 0 };
const _pickOut = { idx: -1, hitMother: false };

function computeSimRayInto(rect, clientX, clientY, outRo, outRd) {
  const u = (clientX - rect.left) / Math.max(1, rect.width);
  const v = (clientY - rect.top) / Math.max(1, rect.height);
  const ndcX = u * 2.0 - 1.0;
  const ndcY = 1.0 - v * 2.0;

  const invP = renderUniformsViews.inv_projection_matrix;
  const invV = renderUniformsViews.inv_view_matrix;

  const vx = invP[0] * ndcX;
  const vy = invP[5] * ndcY;
  const vz = -1.0;
  const vlen = Math.hypot(vx, vy, vz) || 1;
  const dvx = vx / vlen, dvy = vy / vlen, dvz = vz / vlen;

  let rdx = invV[0] * dvx + invV[4] * dvy + invV[8] * dvz;
  let rdy = invV[1] * dvx + invV[5] * dvy + invV[9] * dvz;
  let rdz = invV[2] * dvx + invV[6] * dvy + invV[10] * dvz;
  const rlen = Math.hypot(rdx, rdy, rdz) || 1;
  rdx /= rlen; rdy /= rlen; rdz /= rlen;

  const zOff = renderUniformsViews.render_z_offset[0];
  outRo[0] = invV[12];
  outRo[1] = invV[13];
  outRo[2] = invV[14] - zOff;
  outRd[0] = rdx;
  outRd[1] = rdy;
  outRd[2] = rdz;
}

function rayWoodBlockIntersect(ro, rd, blk, trig) {
  const dx = ro[0] - blk.pos[0];
  const dy = ro[1] - blk.pos[1];
  const dz = ro[2] - blk.pos[2];

  const lox = dx;
  const loy = dy * trig.cos + dz * trig.sin - blk.height * 0.5;
  const loz = -dy * trig.sin + dz * trig.cos;

  const ldx = rd[0];
  const ldy = rd[1] * trig.cos + rd[2] * trig.sin;
  const ldz = -rd[1] * trig.sin + rd[2] * trig.cos;

  const pad = 1.4;
  const hx = blk.halfX + pad;
  const hy = blk.height * 0.5 + pad;
  const hz = blk.halfZ + pad;

  const invX = Math.abs(ldx) > 1e-6 ? 1 / ldx : 1e9;
  const invY = Math.abs(ldy) > 1e-6 ? 1 / ldy : 1e9;
  const invZ = Math.abs(ldz) > 1e-6 ? 1 / ldz : 1e9;

  const t1 = (-hx - lox) * invX, t2 = (hx - lox) * invX;
  const t3 = (-hy - loy) * invY, t4 = (hy - loy) * invY;
  const t5 = (-hz - loz) * invZ, t6 = (hz - loz) * invZ;

  const tmin = Math.max(Math.min(t1, t2), Math.min(t3, t4), Math.min(t5, t6));
  const tmax = Math.min(Math.max(t1, t2), Math.max(t3, t4), Math.max(t5, t6));
  if (tmax < 0 || tmin > tmax) return -1;
  return tmin > 0 ? tmin : tmax;
}

function fail(error) {
  window.loader.hide();
  console.error(error);
  document.getElementById('error-message').style.display = 'block';
  document.getElementById('error-reason').textContent = error.message || String(error);
}

export async function main(adapter) {
  try {
    const { canvas, device, presentationFormat, context, gpuCaps, limits, urlParams, profileEnabled, initialRenderScale } = await init(adapter);
    const fpsBadgeEl = document.getElementById('fps-badge');
    const profileHudEl = document.getElementById('profile-hud');
    let fpsFrames = 0;
    let fpsLastSampleMs = performance.now();
    let lastFpsShown = -1;

    let canvasRect = canvas.getBoundingClientRect();
    const fov = 45 * Math.PI / 180;

    renderUniformsViews.texel_size.set([1.0 / canvas.width, 1.0 / canvas.height]);
    renderUniformsViews.fluid_params.set([1.0, 0.30, 1.0, 0.0]);

    const { maxSingleBuf, vramTier } = limits;
    const gpuMaxCap = Math.min(numParticlesMax, Math.floor(maxSingleBuf / 16) & ~3);
    const minCap = Math.min(50000, gpuMaxCap) & ~3;
    const paramParticles = parseInt(urlParams.get('particles') || '', 10);
    const defaultParticles = gpuCaps.isPhone ? 500000 : (gpuCaps.isMobile ? 1000000 : RIVER_CONFIG.particles);
    const requestedParticles = Number.isFinite(paramParticles) ? paramParticles : defaultParticles;
    const finalParticles = Math.max(minCap, Math.min(gpuMaxCap, requestedParticles)) & ~3;
    if (finalParticles !== requestedParticles) {
      console.warn(`Particle count ${requestedParticles.toLocaleString()} clamped to ${finalParticles.toLocaleString()} (GPU limit ${gpuMaxCap.toLocaleString()}).`);
    }
    if (finalParticles !== 2000000) {
      const scale = finalParticles / 2000000;
      RIVER_CONFIG.particles = finalParticles;
      RIVER_CONFIG.initialBurst = Math.min(finalParticles, Math.max(1, Math.round(RIVER_CONFIG.initialBurst * scale)));
      RIVER_CONFIG.emitRate = Math.max(1, Math.round(RIVER_CONFIG.emitRate * scale));
      RIVER_CONFIG.recycleRate = Math.max(1, Math.round(RIVER_CONFIG.recycleRate * scale));
    }
    const particleCapacity = finalParticles;
    let vramSafeCap = maxSingleBuf >= 1073741824
      ? Math.min(gpuMaxCap, 16000000)
      : (maxSingleBuf >= 268435456 ? Math.min(gpuMaxCap, 8000000) : Math.min(gpuMaxCap, 4000000));
    if (gpuCaps.isPhone) vramSafeCap = Math.min(vramSafeCap, 1000000);
    else if (gpuCaps.isMobile) vramSafeCap = Math.min(vramSafeCap, 2000000);
    vramSafeCap = Math.max(vramSafeCap, finalParticles) & ~3;

    // 500K-16M parity: radius ~ density^(-1/3) on the 0.01 slider grid (1.24 @ 500K, 0.98 @ 1M, 0.78 @ 2M,
    // 0.68 @ 3M, 0.62 @ 4M, 0.57 @ 5M, 0.54 @ 6M, 0.49 @ 8M, 0.46 @ 10M, 0.43 @ 12M, 0.39 @ 16M), per-splat thickness ~ density^(1/6)
    const densityScale = particleCapacity / 2000000;
    const densityInvCbrt = Math.pow(densityScale, -1 / 3);
    const particleRadius = Math.max(0.25, Math.min(1.8, Math.round(0.78 * densityInvCbrt * 100) / 100));
    const fluidRadius = Math.max(0.80 * densityInvCbrt, particleRadius * 1.50);
    renderUniformsViews.sphere_size[0] = fluidRadius;
    renderUniformsViews.sphere_size[1] = particleRadius;
    renderUniformsViews.thick_scale[0] = Math.pow(densityScale, 1 / 6);

    const renderUniformBuffer = device.createBuffer({
      label: 'render uniform buffer',
      size: renderUniformsValues.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // BlockUniforms: 32B header (count/hover/sel/pad + cos/sin/topY/topZ) + 8 * 48B = 416 bytes
    const blockUniformSize = 32 + MAX_BLOCKS * BLOCK_STRIDE_FLOATS * 4;
    const blockBufferData = new ArrayBuffer(blockUniformSize);
    const blockHeaderU32 = new Uint32Array(blockBufferData, 0, 4);
    const blockHeaderI32 = new Int32Array(blockBufferData, 0, 4);
    const blockTimeScaleF32 = new Float32Array(blockBufferData, 12, 1);
    const blockSlopeF32 = new Float32Array(blockBufferData, 16, 4);
    const blockItemsF32 = new Float32Array(blockBufferData, 32);
    const blockItemsU32 = new Uint32Array(blockBufferData, 32);
    const blockBuffer = device.createBuffer({
      label: 'wood blocks uniform buffer',
      size: blockUniformSize,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const MAX_DUCK_CAPACITY = 1024;
    let duckCapacity = INITIAL_DUCK_CAPACITY;
    let duckBuffer = device.createBuffer({
      label: 'floating ducks buffer',
      size: duckCapacity * DUCK_STRIDE_FLOATS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    function ensureDuckCapacity(needed) {
      if (needed <= duckCapacity) return true;
      if (needed > MAX_DUCK_CAPACITY) return false;
      const oldBuffer = duckBuffer;
      const oldBytes = simulator.duckCount * DUCK_STRIDE_FLOATS * 4;
      while (duckCapacity < needed && duckCapacity < MAX_DUCK_CAPACITY) duckCapacity = Math.min(MAX_DUCK_CAPACITY, duckCapacity * 2);
      duckBuffer = device.createBuffer({
        label: `floating ducks buffer (${duckCapacity})`,
        size: duckCapacity * DUCK_STRIDE_FLOATS * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      if (oldBytes > 0) {
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(oldBuffer, 0, duckBuffer, 0, oldBytes);
        device.queue.submit([enc.finish()]);
      }
      simulator.setDuckBuffer(duckBuffer);
      renderer.setDuckBuffer(duckBuffer);
      oldBuffer.destroy();
      return true;
    }

    const startFluidMode = urlParams.get('mode') === 'fluid';
    const boxSize = [BOX_WIDTH, BOX_HEIGHT, BOX_DEPTH];
    const simulator = new MLSMPMSimulator(device, blockBuffer, duckBuffer, boxSize, finalParticles, gpuCaps);
    const renderer = new FluidRenderer(device, canvas, presentationFormat, renderUniformBuffer, blockBuffer, duckBuffer, gpuCaps, simulator);
    if (startFluidMode) {
      renderer.renderMode = 'fluid';
      renderUniformsViews.fluid_style[0] = 1;
    }
    await Promise.all([simulator.initialize(), renderer.initialize()]);
    simulator.setVisBuffers(renderer.visBitsBufs);

    const camera = new Camera(canvas);

    let started = false, rafId = 0, fluidWarmTimer = 0, lost = false, captureMode = false, pendingResize = false, wakeSkip = true;
    const needsLoop = () => !settings.isPaused || pendingResize || pausedRenderDirty
      || blocksDirty || renderUniformsDirty || sceneVisualDirty || isCameraMoving(camera)
      || !renderer.sceneCacheValid || (simulator.numParticles > 0 && !renderer.cullValid)
      || canvas.width !== renderer.texW || canvas.height !== renderer.texH;
    const scheduleFrame = () => { if (started && !rafId && !lost && !captureMode && !document.hidden) rafId = requestAnimationFrame(frame); };
    const stopFrame = () => { if (rafId) { cancelAnimationFrame(rafId); rafId = 0; wakeSkip = true; } };

    let slopeDeg = DEFAULT_SLOPE_DEG;
    let flumeTrig = slopeTrig(slopeDeg);

    let blocks = createDefaultBlocks(slopeDeg);
    let hoveredIdx = -1;
    let hoveringMother = false;
    let selectedIdx = -1;
    let dragPlaneOffset = 9.0;
    let dragOffsetX = 0;
    let dragOffsetS = 0;
    let blocksDirty = true;
    let sceneVisualDirty = true;
    let renderUniformsDirty = true;
    let pausedRenderDirty = false;
    let duckSpawnCounter = 12;

    const adaptiveEnabled = urlParams.get('adaptive') !== '0';
    let userTouchedFastSmooth = urlParams.has('fastSmooth');
    const autoSig = (i) => `${AUTO_LEVELS[i].scale}:${settings.fluidMode && !userTouchedFastSmooth && AUTO_LEVELS[i].fastSmooth}`;
    function findAutoLevel(cur, dir) {
      const s0 = autoSig(cur);
      for (let i = cur + dir; i >= 0 && i < AUTO_LEVELS.length; i += dir) {
        const s = autoSig(i);
        if (s !== s0) {
          if (dir < 0) while (i > 0 && autoSig(i - 1) === s) i--;
          return i;
        }
      }
      return -1;
    }
    const autoGov = createAutoGovernor({ count: AUTO_LEVELS.length, slowNeed: 3, holdMin: 8, findNext: findAutoLevel });

    let pendingMove = false;
    let pendingClientX = 0;
    let pendingClientY = 0;

    const particleCounterEl = document.getElementById('particle-counter');
    let lastCounterParticles = -1;
    let lastCounterDucks = -1;
    let lastCounterUpdateMs = 0;

    function updateParticleCounter(nowMs = performance.now(), force = false) {
      const p = simulator.numParticles;
      const babyDucks = simulator.aliveBabyDucks;
      if (p === lastCounterParticles && babyDucks === lastCounterDucks) return;
      const reachedTarget = p >= simulator.targetParticles;
      const ducksChanged = babyDucks !== lastCounterDucks;
      if (!force && !ducksChanged && !reachedTarget && (nowMs - lastCounterUpdateMs) < 100) return;
      lastCounterParticles = p;
      lastCounterDucks = babyDucks;
      lastCounterUpdateMs = nowMs;
      if (particleCounterEl) {
        particleCounterEl.textContent = `${p.toLocaleString()} particles\n${babyDucks} ducks`;
      }
    }

    function applySlope(newDeg) {
      const clamped = Math.max(MIN_SLOPE_DEG, Math.min(MAX_SLOPE_DEG, newDeg));
      settings.slope = clamped;
      slopeCtrl?.updateDisplay();
      if (clamped === slopeDeg) return;
      slopeDeg = clamped;
      flumeTrig = slopeTrig(slopeDeg);
      simulator.flumeCos = flumeTrig.cos;
      simulator.flumeSin = flumeTrig.sin;
      for (const b of blocks) {
        fromFlumeLocalInto(b.x, 0.0, b.s, flumeTrig, b.pos);
      }
      blocksDirty = true;
      sceneVisualDirty = true;
      renderer.invalidateCull();
      scheduleFrame();
    }

    function syncBlocksToGpu() {
      blockHeaderU32[0] = blocks.length;
      blockHeaderI32[1] = hoveredIdx;
      blockHeaderI32[2] = selectedIdx;
      blockTimeScaleF32[0] = settings.timeScale;
      blockSlopeF32[0] = flumeTrig.cos;
      blockSlopeF32[1] = flumeTrig.sin;
      blockSlopeF32[2] = flumeTrig.topY;
      blockSlopeF32[3] = flumeTrig.topZ;

      for (let i = 0; i < blocks.length; i++) {
        const b = blocks[i];
        const o = i * BLOCK_STRIDE_FLOATS;
        blockItemsF32[o + 0] = b.pos[0];
        blockItemsF32[o + 1] = b.pos[1];
        blockItemsF32[o + 2] = b.pos[2];
        blockItemsF32[o + 3] = b.halfX;
        blockItemsF32[o + 4] = b.vel[0];
        blockItemsF32[o + 5] = b.vel[1];
        blockItemsF32[o + 6] = b.vel[2];
        blockItemsF32[o + 7] = b.halfZ;
        blockItemsF32[o + 8] = b.height;
        blockItemsU32[o + 9] = b.snapped ? 1 : 0;
        blockItemsU32[o + 10] = b.tone;
        blockItemsF32[o + 11] = b.s;
      }
      device.queue.writeBuffer(blockBuffer, 0, blockBufferData);
      blocksDirty = false;
    }

    function resetCameraView() {
      const cam = RIVER_CONFIG.camera;
      const w = canvas.clientWidth || canvas.width || 1;
      const h = canvas.clientHeight || canvas.height || 1;
      const aspect = Math.max(0.1, w / Math.max(1, h));
      const portrait = aspect < 1.0;
      const dist = portrait ? cam.distance * Math.min(1.9, 0.88 / aspect) : cam.distance;
      const target = [
        portrait ? FLUME_CENTER_X : cam.target[0],
        cam.target[1],
        cam.target[2] + renderUniformsViews.render_z_offset[0],
      ];
      camera.reset(canvas, dist, target, fov, cam.xTheta, cam.yTheta);
      scheduleFrame();
    }

    // Reset River (R) preserves all wood planks right where you built them
    function resetRiverOnly() {
      duckSpawnCounter = 12;

      renderUniformsViews.box_size.set(boxSize);
      renderUniformsViews.render_z_offset[0] = -BOX_DEPTH * 0.5;
      renderUniformsViews.sim_time[0] = 0;
      renderUniformsDirty = true;

      for (const b of blocks) b.vel.fill(0);

      simulator.flumeCos = flumeTrig.cos;
      simulator.flumeSin = flumeTrig.sin;
      simulator.resetRiver(RIVER_CONFIG, boxSize);
      simulator.uploadDucks(createInitialDucks(12, slopeDeg));
      renderer.invalidateCull();
      renderer.invalidateDucks();
      syncBlocksToGpu();
      autoGov.reset(true);
      updateAddParticlesLabel();
      updateParticleCounter(performance.now(), true);
      scheduleFrame();
    }

    function resetBlocksOnly() {
      blocks = createDefaultBlocks(slopeDeg);
      hoveredIdx = -1;
      selectedIdx = -1;
      blocksDirty = true;
      sceneVisualDirty = true;
      renderer.invalidateCull();
      syncBlocksToGpu();
      scheduleFrame();
    }

    // Spawns 5 to 10 baby ducks across the river (they wash off the end and vanish, no respawn)
    function triggerDropDuckFlock(fixedCount = 0) {
      const batch = fixedCount > 0 ? fixedCount : (5 + Math.floor(Math.random() * 6));
      const room = MAX_DUCK_CAPACITY - simulator.duckCount;
      if (room <= 0) return;
      const count = Math.min(batch, room);
      if (!ensureDuckCapacity(simulator.duckCount + count)) return;
      const flock = new Array(count);
      const lipY = waterfallLipY(flumeTrig);
      for (let i = 0; i < count; i++) {
        duckSpawnCounter++;
        const duck = createRandomTopDuck(duckSpawnCounter, slopeDeg);
        const band = (i + Math.random() * 0.75) / count;
        const x = 26.0 + band * 176.0;
        const z = flumeTrig.topZ - 12.0 + Math.random() * 8.0;
        duck.pos = [x, lipY + 7.5 + (i % 3) * 1.4, z];
        flock[i] = duck;
      }
      simulator.spawnDuckFlock(flock);
      pausedRenderDirty = true;
      updateParticleCounter(performance.now(), true);
      scheduleFrame();
    }

    const addParticlesStep = gpuCaps.isPhone ? 500000 : 1000000;
    const addParticlesText = gpuCaps.isPhone ? 'Add 500K Particles (A)' : 'Add 1M Particles (A)';
    let addParticlesCtrl = null;
    function updateAddParticlesLabel() {
      if (!addParticlesCtrl) return;
      if (simulator.targetParticles >= vramSafeCap) {
        addParticlesCtrl.name(`Max Particles (${(vramSafeCap / 1e6).toFixed(0)}M)`);
      } else {
        addParticlesCtrl.name(addParticlesText);
      }
    }

    function triggerAddParticles(delta = addParticlesStep) {
      const add = Math.min(delta, vramSafeCap - simulator.targetParticles) & ~3;
      if (add <= 0) {
        updateAddParticlesLabel();
        return 0;
      }
      const needed = simulator.targetParticles + add;
      if (needed > simulator.particleCapacity) {
        simulator.growCapacity(needed);
        renderer.setParticleBuffers();
        simulator.setVisBuffers(renderer.visBitsBufs);
      }
      const added = simulator.queueCannonBurst(add);
      if (settings.isPaused) applyPaused(false);
      else if (added > 0) autoGov.reset(true);
      updateAddParticlesLabel();
      updateParticleCounter(performance.now(), true);
      scheduleFrame();
      return added;
    }

    function snapAndPlaceBlock(idx, rawX, rawS) {
      const a = blocks[idx];
      for (const b of blocks) b.snapped = 0;

      let x = rawX;
      let s = rawS;
      let snappedPartner = -1;
      let bestSnapDist = 14.0;

      function trySnap(partner, targetX, targetS, bias = 1) {
        const dist = Math.hypot(rawX - targetX, rawS - targetS);
        if (dist < bestSnapDist * bias) {
          bestSnapDist = dist;
          x = targetX;
          s = targetS;
          snappedPartner = partner;
        }
      }

      for (let j = 0; j < blocks.length; j++) {
        if (j === idx) continue;
        const b = blocks[j];
        if (Math.abs(rawS - b.s) < 11.5) {
          trySnap(j, b.x + b.halfX + a.halfX, b.s);
          trySnap(j, b.x - b.halfX - a.halfX, b.s);
        }
        if (Math.abs(rawX - b.x) < 8.0) {
          trySnap(j, b.x, b.s - b.halfZ - a.halfZ, 0.85);
          trySnap(j, b.x, b.s + b.halfZ + a.halfZ, 0.85);
        }
      }

      const minX = FLUME_CENTER_X - FLUME_HALF_W + a.halfX;
      const maxX = FLUME_CENTER_X + FLUME_HALF_W - a.halfX;
      if (snappedPartner < 0) {
        if (Math.abs(x - minX) < 6.0) x = minX;
        else if (Math.abs(x - maxX) < 6.0) x = maxX;
      }

      const minS = -108.0 + a.halfZ;
      const maxS = 120.0 - a.halfZ;
      x = Math.max(minX, Math.min(maxX, x));
      s = Math.max(minS, Math.min(maxS, s));

      for (let pass = 0; pass < 2; pass++) {
        let moved = false;
        for (let j = 0; j < blocks.length; j++) {
          if (j === idx) continue;
          const b = blocks[j];
          const overlapX = (a.halfX + b.halfX) - Math.abs(x - b.x);
          const overlapS = (a.halfZ + b.halfZ) - Math.abs(s - b.s);
          if (overlapX > 0.05 && overlapS > 0.05) {
            if (overlapX < overlapS) x += (x >= b.x ? overlapX : -overlapX);
            else s += (s >= b.s ? overlapS : -overlapS);
            moved = true;
          }
        }
        const px = x, ps = s;
        x = Math.max(minX, Math.min(maxX, x));
        s = Math.max(minS, Math.min(maxS, s));
        if (x !== px || s !== ps) moved = true;
        if (!moved) break;
      }

      if (snappedPartner >= 0) {
        a.snapped = 1;
        blocks[snappedPartner].snapped = 1;
        for (let j = 0; j < blocks.length; j++) {
          if (j === idx) continue;
          const b = blocks[j];
          if (Math.abs(s - b.s) < 0.25 && Math.abs(Math.abs(x - b.x) - (a.halfX + b.halfX)) < 0.35) {
            blocks[j].snapped = 1;
          }
        }
      }

      a.x = x;
      a.s = s;
      fromFlumeLocalInto(x, 0.0, s, flumeTrig, a.pos);
    }

    function rayToMother(clientX, clientY) {
      computeSimRayInto(canvasRect, clientX, clientY, _rayRo, _rayRd);
      const dx = _rayRo[0] - FLUME_CENTER_X;
      const dy = _rayRo[1] - (waterfallLipY(flumeTrig) + WATERFALL_BACK_WALL_H + 12.2);
      const dz = _rayRo[2] - (flumeTrig.topZ - 21.0);
      const b = dx * _rayRd[0] + dy * _rayRd[1] + dz * _rayRd[2];
      const c = dx * dx + dy * dy + dz * dz - 17.0 * 17.0;
      const disc = b * b - c;
      if (disc < 0) return -1;
      const root = Math.sqrt(disc);
      return -b - root > 0 ? -b - root : -b + root;
    }

    function pickTargetInto(clientX, clientY) {
      const tMother = rayToMother(clientX, clientY);

      let bestIdx = -1;
      if (settings.movableBlocks) {
        let bestT = tMother > 0 ? tMother : Infinity;
        for (let i = 0; i < blocks.length; i++) {
          const t = rayWoodBlockIntersect(_rayRo, _rayRd, blocks[i], flumeTrig);
          if (t > 0 && t < bestT) {
            bestT = t;
            bestIdx = i;
          }
        }
      }
      _pickOut.idx = bestIdx;
      _pickOut.hitMother = tMother > 0 && bestIdx < 0;
      return _pickOut;
    }

    function intersectDeckPlaneInto(ro, rd, planeOffset) {
      const denom = rd[1] * flumeTrig.cos + rd[2] * flumeTrig.sin;
      if (Math.abs(denom) < 1e-4) return null;
      const curQy = (ro[1] - FLUME_MID_Y) * flumeTrig.cos + (ro[2] - FLUME_MID_Z) * flumeTrig.sin;
      const t = (planeOffset - curQy) / denom;
      if (t <= 0) return null;
      const dy = ro[1] + rd[1] * t - FLUME_MID_Y;
      const dz = ro[2] + rd[2] * t - FLUME_MID_Z;
      _planeOut.x = ro[0] + rd[0] * t;
      _planeOut.s = -dy * flumeTrig.sin + dz * flumeTrig.cos;
      return _planeOut;
    }

    function releaseBlock() {
      pendingMove = false;
      canvas.classList.remove('dragging-cam', 'dragging-ob');
      if (selectedIdx < 0) return;
      blocks[selectedIdx].vel.fill(0);
      for (const b of blocks) b.snapped = 0;
      selectedIdx = -1;
      blocksDirty = true;
      sceneVisualDirty = true;
      scheduleFrame();
    }

    function cancelBlockInteraction() {
      releaseBlock();
      if (hoveredIdx >= 0) {
        hoveredIdx = -1;
        blocksDirty = true;
        sceneVisualDirty = true;
        scheduleFrame();
      }
      hoveringMother = false;
      canvas.classList.remove('hover-ob');
    }

    function processPendingPointerMove() {
      if (!pendingMove) return;
      pendingMove = false;
      if (settings.isPaused) {
        if (selectedIdx >= 0 || hoveredIdx >= 0 || hoveringMother) cancelBlockInteraction();
        return;
      }
      if (selectedIdx >= 0) {
        computeSimRayInto(canvasRect, pendingClientX, pendingClientY, _rayRo, _rayRd);
        const hit = intersectDeckPlaneInto(_rayRo, _rayRd, dragPlaneOffset);
        if (hit) {
          const b = blocks[selectedIdx];
          const ox = b.pos[0], oy = b.pos[1], oz = b.pos[2];
          const hadVel = b.vel[0] !== 0 || b.vel[1] !== 0 || b.vel[2] !== 0;
          let oldSnapMask = 0;
          for (let j = 0; j < blocks.length; j++) if (blocks[j].snapped) oldSnapMask |= (1 << j);
          snapAndPlaceBlock(selectedIdx, hit.x + dragOffsetX, hit.s + dragOffsetS);
          let newSnapMask = 0;
          for (let j = 0; j < blocks.length; j++) if (blocks[j].snapped) newSnapMask |= (1 << j);
          const posChanged = b.pos[0] !== ox || b.pos[1] !== oy || b.pos[2] !== oz;
          const snapChanged = newSnapMask !== oldSnapMask;
          b.vel[0] = Math.max(-2.6, Math.min(2.6, (b.pos[0] - ox) * 0.55));
          b.vel[1] = Math.max(-2.6, Math.min(2.6, (b.pos[1] - oy) * 0.55));
          b.vel[2] = Math.max(-2.6, Math.min(2.6, (b.pos[2] - oz) * 0.55));
          if (posChanged || snapChanged) sceneVisualDirty = true;
          if (posChanged || snapChanged || hadVel) blocksDirty = true;
        }
        return;
      }

      if (!camera.isDragging && !camera.isPanning && camera.mode === 'orbit') {
        const pick = pickTargetInto(pendingClientX, pendingClientY);
        if (pick.idx !== hoveredIdx || pick.hitMother !== hoveringMother) {
          const blockHoverChanged = pick.idx !== hoveredIdx;
          hoveredIdx = pick.idx;
          hoveringMother = pick.hitMother;
          canvas.classList.toggle('hover-ob', pick.idx >= 0 || pick.hitMother);
          if (blockHoverChanged) {
            blocksDirty = true;
            sceneVisualDirty = true;
          }
        }
      }
    }

    camera.onPointerDown = (event) => {
      if (event.button !== 0 || camera.mode !== 'orbit') return false;
      pendingMove = false;
      if (settings.isPaused) {
        canvas.classList.add('dragging-cam');
        return false;
      }
      const pick = pickTargetInto(event.clientX, event.clientY);

      if (pick.hitMother) {
        simulator.motherBounce = 1.0;
        triggerDropDuckFlock(8);
        return true;
      }

      if (pick.idx >= 0) {
        selectedIdx = pick.idx;
        hoveredIdx = pick.idx;
        const b = blocks[pick.idx];
        dragPlaneOffset = b.height * 0.5;
        const hit = intersectDeckPlaneInto(_rayRo, _rayRd, dragPlaneOffset);
        if (hit) {
          dragOffsetX = b.x - hit.x;
          dragOffsetS = b.s - hit.s;
        } else {
          dragOffsetX = 0;
          dragOffsetS = 0;
        }
        canvas.classList.add('dragging-ob');
        canvas.classList.remove('hover-ob');
        blocksDirty = true;
        sceneVisualDirty = true;
        syncBlocksToGpu();
        return true;
      }
      canvas.classList.add('dragging-cam');
      return false;
    };

    canvas.addEventListener('pointermove', (event) => {
      pendingClientX = event.clientX;
      pendingClientY = event.clientY;
      pendingMove = true;
      if (!settings.isPaused) scheduleFrame();
    });
    window.addEventListener('mousemove', () => { if (camera.dirty || camera.isLocked || camera.isDragging || camera.isPanning) scheduleFrame(); });
    document.addEventListener('keydown', () => { if (isCameraMoving(camera)) scheduleFrame(); }, true);
    for (const ev of ['wheel', 'touchstart', 'touchmove']) canvas.addEventListener(ev, scheduleFrame, { passive: true });

    window.addEventListener('pointerup', releaseBlock);
    window.addEventListener('pointercancel', releaseBlock);
    window.addEventListener('blur', cancelBlockInteraction);

    let savedNormalScale = 1.0;
    let timeScaleCtrl, fluidModeCtrl, renderScaleCtrl, fastSmoothCtrl, particleRadiusCtrl;
    let pauseCtrl, movableBlocksCtrl, slopeCtrl, cameraModeCtrl, flySpeedCtrl;

    const maxBufLabel = maxSingleBuf >= 1073741824
      ? `${(maxSingleBuf / 1073741824).toFixed(1)}G`
      : `${Math.round(maxSingleBuf / 1048576)}M`;
    const featTags = [
      gpuCaps.subgroups ? 'sg' : null,
      gpuCaps.f16 ? 'f16' : null,
      gpuCaps.timestampQuery ? 'ts' : null,
    ].filter(Boolean).join('+') || 'core';

    const passTimingEnabled = profileEnabled && urlParams.get('passTiming') === '1';
    const gpuProfiler = (profileEnabled && gpuCaps.timestampQuery)
      ? new (await import('./profiler.js?v=20261225b')).GpuProfiler(device, true, passTimingEnabled)
      : null;

    const profileState = {
      enabled: profileEnabled,
      hasTimestampQuery: gpuCaps.timestampQuery,
      passTiming: passTimingEnabled,
      gpuMs: 0,
      gpuMsEma: -1,
      hwGpuMs: -1,
      hwGpuMsEma: -1,
      passes: gpuProfiler ? gpuProfiler.passes : {},
      cpuMs: 0,
      cpuMsEma: -1,
      fps: 0,
      visCount: -1,
      width: canvas.width,
      height: canvas.height,
      renderScale: initialRenderScale,
      autoLevel: 0,
      autoScale: AUTO_LEVELS[0].scale,
      vramTier,
      maxSingleBufBytes: maxSingleBuf,
      gpuMaxCap,
      vramSafeCap,
      samples: 0,
    };

    if (gpuProfiler) {
      gpuProfiler.onSample = (p) => {
        profileState.hwGpuMs = p.totalMs;
        profileState.hwGpuMsEma = p.totalMsEma;
        profileState.passes = p.passes;
      };
    }

    let profileEpoch = 0;
    let profileGpuPending = false;
    let profileGpuSubmitMs = 0;
    let profileGpuEpoch = 0;
    let profileVisReadbackBuf = null;
    let profileVisPending = false;
    let profileVisEpoch = 0;
    let profileLastVisCopyMs = 0;
    let profileLastHudMs = 0;
    let lastProfileHudText = '';
    const onProfileGpuDone = () => {
      const gpuMs = performance.now() - profileGpuSubmitMs;
      profileGpuPending = false;
      if (profileGpuEpoch !== profileEpoch || !(gpuMs > 0 && gpuMs < 2000)) return;
      profileState.gpuMs = gpuMs;
      profileState.gpuMsEma = profileState.gpuMsEma < 0 ? gpuMs : (profileState.gpuMsEma * 0.85 + gpuMs * 0.15);
      profileState.samples++;
    };
    const onProfileGpuError = () => {
      profileGpuPending = false;
    };
    const onProfileVisMapped = () => {
      try {
        if (profileVisEpoch === profileEpoch) {
          const arr = new Uint32Array(profileVisReadbackBuf.getMappedRange());
          let v = 0;
          for (let i = 1; i < arr.length; i += 4) v += arr[i];
          profileState.visCount = v;
        }
      } finally {
        profileVisReadbackBuf.unmap();
        profileVisPending = false;
      }
    };
    const onProfileVisError = () => {
      profileVisPending = false;
    };
    function resetProfileStats() {
      profileEpoch++;
      if (gpuProfiler) gpuProfiler.resetStats();
      profileState.passes = gpuProfiler ? gpuProfiler.passes : {};
      profileState.hwGpuMs = -1;
      profileState.hwGpuMsEma = -1;
      profileState.gpuMs = 0;
      profileState.gpuMsEma = -1;
      profileState.cpuMs = 0;
      profileState.cpuMsEma = -1;
      profileState.samples = 0;
      profileState.visCount = -1;
      profileLastVisCopyMs = 0;
    }
    if (profileEnabled) {
      if (profileHudEl) {
        profileHudEl.style.display = 'block';
        const scaleLabel = initialRenderScale === 'Auto' ? `Auto ${AUTO_LEVELS[autoGov.level].scale}x` : initialRenderScale;
        lastProfileHudText = `GPU --ms · -- FPS · ${canvas.width}x${canvas.height} (${scaleLabel}) · ${vramTier} (${maxBufLabel} ${featTags})`;
        profileHudEl.textContent = lastProfileHudText;
      }
      profileVisReadbackBuf = device.createBuffer({
        label: 'profile visible count readback',
        size: renderer.bucketArgsBuffer.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    function applyPaused(on) {
      settings.isPaused = !!on;
      if (settings.isPaused) {
        cancelBlockInteraction();
      } else {
        fpsFrames = 0;
        fpsLastSampleMs = performance.now();
        autoGov.reset(false);
        scheduleFrame();
      }
      pauseCtrl?.updateDisplay();
    }

    function applyFluidMode(on) {
      const enabled = !!on;
      settings.fluidMode = enabled;
      fluidModeCtrl?.updateDisplay();
      if (enabled && !renderer.fluidInitialized) {
        renderer.setRenderMode('fluid', (err) => {
          if (!err) { document.getElementById('error-message').style.display = ''; applyFluidMode(true); return; }
          settings.fluidMode = false;
          fluidModeCtrl?.updateDisplay();
          fail(err);
        });
        return;
      }
      renderer.setRenderMode(enabled ? 'fluid' : 'particles');
      renderUniformsViews.fluid_style[0] = enabled ? 1 : 0;
      renderUniformsDirty = true;
      pausedRenderDirty = true;
      renderer.invalidateCull();
      if (!enabled && settings.renderScale === 'Auto' && autoGov.level > 0) {
        autoGov.setLevel(0);
        applyAutoLevel(0);
      } else {
        autoGov.reset(true);
      }
      scheduleFrame();
    }

    function applyCanvasResolution() {
      canvasRect = canvas.getBoundingClientRect();
      const autoScale = settings.renderScale === 'Auto' ? AUTO_LEVELS[autoGov.level].scale : 1.0;
      const { width: newW, height: newH } = computeCanvasBackingSize(canvas, limits, settings.renderScale, autoScale);
      if (newW !== canvas.width || newH !== canvas.height) {
        canvas.width = newW;
        canvas.height = newH;
        renderUniformsViews.texel_size.set([1.0 / newW, 1.0 / newH]);
        renderUniformsDirty = true;
        sceneVisualDirty = true;
        renderer.invalidateCull();
        profileState.width = newW;
        profileState.height = newH;
      }
      camera.setProjection(canvas, fov);
    }

    function applyAutoLevel(nextLevel) {
      const lvl = AUTO_LEVELS[nextLevel];
      profileState.autoLevel = nextLevel;
      profileState.autoScale = lvl.scale;
      if (!userTouchedFastSmooth && settings.fastSmooth !== lvl.fastSmooth) {
        applyFastSmooth(lvl.fastSmooth);
      }
      pendingResize = true;
      scheduleFrame();
    }

    function applyRenderScale(mode) {
      const next = normalizeRenderScale(mode);
      settings.renderScale = next;
      renderScaleCtrl?.updateDisplay();
      profileState.renderScale = next;
      autoGov.setLevel(0);
      profileState.autoLevel = 0;
      profileState.autoScale = AUTO_LEVELS[0].scale;
      if (!userTouchedFastSmooth) applyFastSmooth(false);
      pendingResize = true;
      scheduleFrame();
    }

    function setFastSmooth(on) {
      userTouchedFastSmooth = true;
      autoGov.reset(true);
      applyFastSmooth(on);
    }

    function applyFastSmooth(on) {
      const enabled = !!on;
      settings.fastSmooth = enabled;
      fastSmoothCtrl?.updateDisplay();
      renderer.setFastSmooth(enabled);
      pausedRenderDirty = true;
      scheduleFrame();
    }

    function applyTimeScale(val) {
      const clamped = Math.max(0.05, Math.min(1.0, val));
      settings.timeScale = clamped;
      timeScaleCtrl?.updateDisplay();
      if (clamped === simulator.timeScale) return;
      simulator.timeScale = clamped;
      blocksDirty = true;
      scheduleFrame();
    }

    function applyParticleRadius(r) {
      const clamped = Math.max(0.25, Math.min(1.8, r));
      settings.particleRadius = clamped;
      particleRadiusCtrl?.updateDisplay();
      const fluidRadius = Math.max(0.80 * densityInvCbrt, clamped * 1.50);
      const size = renderUniformsViews.sphere_size;
      if (size[0] === Math.fround(fluidRadius) && size[1] === Math.fround(clamped)) return;
      size[0] = fluidRadius;
      size[1] = clamped;
      renderUniformsDirty = true;
      renderer.invalidateCull();
      scheduleFrame();
    }

    function applyLighting() {
      const rad = settings.lightAngle * Math.PI / 180.0;
      const ca = Math.fround(Math.cos(rad));
      const sa = Math.fround(Math.sin(rad));
      const light = renderUniformsViews.fluid_params;
      if (ca !== light[2] || sa !== light[3]) sceneVisualDirty = true;
      else if (light[0] === Math.fround(settings.lightIntensity) && light[1] === Math.fround(settings.rimGlow)) return;
      light.set([settings.lightIntensity, settings.rimGlow, ca, sa]);
      renderUniformsDirty = true;
      scheduleFrame();
    }

    const startFastSmooth = urlParams.get('fastSmooth') === '1';
    const settings = {
      fluidMode: startFluidMode,
      addParticles: () => triggerAddParticles(addParticlesStep),
      renderScale: initialRenderScale,
      fastSmooth: startFastSmooth,
      movableBlocks: false,
      slope: DEFAULT_SLOPE_DEG,
      timeScale: 1.0,
      particleRadius: particleRadius,
      lightIntensity: 1.0,
      rimGlow: 0.30,
      lightAngle: 0,
      spawnDucks: () => triggerDropDuckFlock(),
      resetRiver: resetRiverOnly,
      resetBlocks: resetBlocksOnly,
      isPaused: false,
      cameraMode: 'orbit',
      flySpeed: camera.flyBaseSpeed,
      resetView: resetCameraView,
    };
    if (startFluidMode) applyFluidMode(true);
    if (startFastSmooth) applyFastSmooth(true);

    const flySpeedEl = document.getElementById('fly-speed');
    const flyHintEl = document.getElementById('fly-hint');
    const crosshairEl = document.getElementById('crosshair');
    let flyLockErrorText = '';
    let flyLockErrorTimer = 0;

    function syncFlyHud() {
      const inFly = camera.mode === 'fly';
      const locked = inFly && camera.isLocked;
      canvas.classList.toggle('fly-unlocked', inFly && !locked);
      canvas.classList.toggle('fly-locked', locked);
      if (crosshairEl) crosshairEl.style.display = locked ? 'block' : 'none';
      if (flySpeedEl) {
        if (inFly) {
          const eff = Math.round(camera.getEffectiveFlySpeed());
          const tag = camera.keys.fast ? 'Boost' : 'Fly';
          flySpeedEl.textContent = `${tag} ${eff} u/s` + (locked ? ' · Esc unlock' : '');
          flySpeedEl.style.display = 'block';
        } else {
          flySpeedEl.style.display = 'none';
        }
      }
      if (flyHintEl) {
        if (inFly && !locked) {
          flyHintEl.textContent = flyLockErrorText || 'Click canvas to immerse cursor · Arrows fly · Space/C up/down · Shift boost · Wheel speed · V orbit';
          flyHintEl.style.display = 'block';
        } else {
          flyHintEl.style.display = 'none';
        }
      }
    }

    function applyCameraMode(mode, opts) {
      const next = mode === 'fly' ? 'fly' : 'orbit';
      settings.cameraMode = next;
      camera.focusCanvas();
      if (next === 'fly') cancelBlockInteraction();
      flyLockErrorText = '';
      camera.setMode(next, opts);
      if (next === 'orbit') {
        resetCameraView();
      }
      cameraModeCtrl?.updateDisplay();
      syncFlyHud();
      scheduleFrame();
      requestAnimationFrame(() => camera.focusCanvas());
    }

    function applyMovableBlocks(on) {
      settings.movableBlocks = !!on;
      movableBlocksCtrl?.updateDisplay();
      if (settings.movableBlocks && camera.mode === 'fly') {
        applyCameraMode('orbit');
      }
      if (!settings.movableBlocks) cancelBlockInteraction();
    }

    camera.onStateChange = () => {
      if (camera.isLocked) flyLockErrorText = '';
      settings.flySpeed = Math.round(camera.flyBaseSpeed);
      flySpeedCtrl?.updateDisplay();
      syncFlyHud();
      if (camera.dirty) scheduleFrame();
    };
    camera.onLockError = () => {
      flyLockErrorText = 'Click canvas to immerse cursor (or drag to look) · Arrows fly · V orbit';
      syncFlyHud();
      clearTimeout(flyLockErrorTimer);
      flyLockErrorTimer = setTimeout(() => {
        flyLockErrorText = '';
        syncFlyHud();
      }, 3000);
    };
    camera.onLockedClick = () => {
      if (settings.isPaused) return;
      const cx = canvasRect.left + canvasRect.width * 0.5;
      const cy = canvasRect.top + canvasRect.height * 0.5;
      if (rayToMother(cx, cy) > 0) {
        simulator.motherBounce = 1.0;
        triggerDropDuckFlock(8);
      }
    };

    function initGui() {
      if (!window.dat) return;
      const focusAfter = apply => value => {
        apply(value);
        camera.focusCanvas();
      };
      const gui = new window.dat.GUI({ width: 235 });
      fluidModeCtrl = gui.add(settings, 'fluidMode').name('Fluid Render (F)').onChange(focusAfter(applyFluidMode));
      addParticlesCtrl = gui.add(settings, 'addParticles').name('Add 1M Particles (A)');
      renderScaleCtrl = gui.add(settings, 'renderScale', ['Auto', '1.0x', '0.75x', '0.5x']).name('Render Scale').onChange(focusAfter(applyRenderScale));
      fastSmoothCtrl = gui.add(settings, 'fastSmooth').name('Fast Smooth').onChange(focusAfter(setFastSmooth));
      movableBlocksCtrl = gui.add(settings, 'movableBlocks').name('Move Blocks (M)').onChange(focusAfter(applyMovableBlocks));
      slopeCtrl = gui.add(settings, 'slope', MIN_SLOPE_DEG, MAX_SLOPE_DEG, 0.5).name('Slope (°)').onChange(applySlope);
      timeScaleCtrl = gui.add(settings, 'timeScale', 0.05, 1.0, 0.05).name('Slow Mode (S)').onChange(applyTimeScale);
      particleRadiusCtrl = gui.add(settings, 'particleRadius', 0.30, 1.60, 0.01).name('Particle Radius').onChange(applyParticleRadius);
      gui.add(settings, 'lightIntensity', 0.30, 2.00, 0.05).name('Light Intensity').onChange(applyLighting);
      gui.add(settings, 'rimGlow', 0.00, 1.50, 0.05).name('Rim Glow').onChange(applyLighting);
      gui.add(settings, 'lightAngle', -180, 180, 5).name('Light Angle (°)').onChange(applyLighting);
      gui.add(settings, 'spawnDucks').name('Spawn Ducks (U)');
      gui.add(settings, 'resetRiver').name('Reset River (R)');
      gui.add(settings, 'resetBlocks').name('Reset Wood Planks');
      pauseCtrl = gui.add(settings, 'isPaused').name('Pause (P)').onChange(focusAfter(applyPaused));
      cameraModeCtrl = gui.add(settings, 'cameraMode', { 'Orbit': 'orbit', 'Free Fly': 'fly' }).name('Camera (V)').onChange(applyCameraMode);
      flySpeedCtrl = gui.add(settings, 'flySpeed', 10, 400, 5).name('Fly Speed').onChange(focusAfter(v => camera.setFlySpeed(v)));
      gui.add(settings, 'resetView').name('Reset View');
      if (matchMedia('(max-width:768px),(max-height:500px),(pointer:coarse)').matches) gui.close();
      updateAddParticlesLabel();
    }

    document.addEventListener('keydown', (event) => {
      if (event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;
      const tgt = event.target;
      const isTextInput = tgt && tgt.tagName === 'INPUT' && tgt.type !== 'checkbox' && tgt.type !== 'button' && tgt.type !== 'range';
      if (!camera.isLocked && (isTextInput || tgt?.tagName === 'SELECT')) return;
      if (event.code === 'KeyF') applyFluidMode(!settings.fluidMode);
      else if (event.code === 'KeyM') applyMovableBlocks(!settings.movableBlocks);
      else if (event.code === 'KeyV') applyCameraMode(camera.mode === 'fly' ? 'orbit' : 'fly');
      else if (event.code === 'KeyP') applyPaused(!settings.isPaused);
      else if (event.code === 'KeyA') triggerAddParticles();
      else if (event.code === 'KeyU') triggerDropDuckFlock();
      else if (event.code === 'KeyR') resetRiverOnly();
      else if (event.code === 'KeyS') {
        if (settings.timeScale > 0.25) {
          savedNormalScale = settings.timeScale;
          applyTimeScale(0.15);
        } else {
          applyTimeScale(savedNormalScale > 0.25 ? savedNormalScale : 1.0);
        }
      }
    });

    window.addEventListener('resize', () => {
      pendingResize = true;
      autoGov.reset(true);
      scheduleFrame();
    });
    document.addEventListener('visibilitychange', () => {
      autoGov.reset(false);
      profileGpuEpoch = -1;
      fpsFrames = 0;
      fpsLastSampleMs = performance.now();
      if (document.hidden) stopFrame();
      else if (needsLoop()) scheduleFrame();
    });
    window.addEventListener('pageshow', (e) => { if (e.persisted) { autoGov.reset(false); pausedRenderDirty = true; if (!document.hidden) scheduleFrame(); } });
    window.addEventListener('pagehide', (e) => {
      stopFrame();
      if (!e.persisted) { clearTimeout(fluidWarmTimer); renderer.disposed = true; lost = true; device.destroy(); }
    });

    resetRiverOnly();
    resetCameraView();

    window.__riverBench = {
      simulator,
      renderer,
      camera,
      settings,
      get blocks() { return blocks; },
      markBlocksDirty: () => { blocksDirty = true; sceneVisualDirty = true; renderer.invalidateCull(); scheduleFrame(); },
      gpuCaps,
      profile: profileState,
      profiler: gpuProfiler,
      resetProfileStats,
      setFluidMode: applyFluidMode,
      setRenderScale: applyRenderScale,
      setFastSmooth,
      setMovableBlocks: applyMovableBlocks,
      setCameraMode: applyCameraMode,
      setFlySpeed: (v) => camera.setFlySpeed(v),
      setSlope: applySlope,
      setTimeScale: applyTimeScale,
      setRadius: applyParticleRadius,
      setThickScale: (v) => { renderUniformsViews.thick_scale[0] = v; renderUniformsDirty = true; scheduleFrame(); },
      setLighting: (i, rim, ang) => { settings.lightIntensity = i; settings.rimGlow = rim; settings.lightAngle = ang; applyLighting(); },
      spawnDucks: (n) => triggerDropDuckFlock(n || 8),
      addParticles: triggerAddParticles,
      resetRiver: resetRiverOnly,
      setPaused: applyPaused,
      setCaptureMode: (on) => {
        captureMode = !!on;
        if (captureMode) { clearTimeout(fluidWarmTimer); settings.isPaused = true; cancelBlockInteraction(); stopFrame(); }
        else if (needsLoop()) scheduleFrame();
      },
      stepCaptureFrame: async (dt = 1 / 60, render = true) => {
        if (renderer.modeReady) await renderer.modeReady;
        if (simulator.motherBounce > 0) {
          simulator.motherBounce = Math.max(0, simulator.motherBounce - dt * 2.2 * settings.timeScale);
        }
        if (blocksDirty) syncBlocksToGpu();
        const enc = device.createCommandEncoder();
        if (render) {
          renderer.prepareSceneCache(enc, uploadRenderUniforms(settings.fluidMode));
        } else {
          renderer.invalidateCull();
        }
        simulator.execute(enc, render ? prepareCullHook : null, render ? appendCullHook : null, render ? probeCamHook : null, null);
        if (render) renderer.executeRender(context, enc, simulator.numParticles, simulator.duckCount, null);
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        if (render) updateParticleCounter(performance.now(), true);
        return { particles: simulator.numParticles, ducks: simulator.duckCount, simTime: simulator.simTime };
      },
    };

    let frameCameraChanged = false;
    function uploadRenderUniforms(animate) {
      if (animate) renderUniformsViews.sim_time[0] = simulator.simTime;
      frameCameraChanged = camera.dirty;
      if (camera.dirty || renderUniformsDirty) {
        device.queue.writeBuffer(renderUniformBuffer, 0, renderUniformsValues);
        camera.dirty = false;
        renderUniformsDirty = false;
      } else if (animate) {
        device.queue.writeBuffer(renderUniformBuffer, renderUniformsViews.sim_time.byteOffset, renderUniformsViews.sim_time);
      }
      const sceneDirty = frameCameraChanged || sceneVisualDirty;
      sceneVisualDirty = false;
      return sceneDirty;
    }
    const prepareCullHook = (enc, count, willSort) => renderer.prepareCull(enc, count, willSort, frameCameraChanged);
    const probeCamHook = (pass) => renderer.appendCamWaterProbe(pass);
    const appendCullHook = (pass, count, posIdx, enc, prof) => renderer.appendCull(pass, count, posIdx, enc, prof);

    let lastTime = performance.now();
    let prevRawMs = lastTime;
    let framesInFlight = 0;
    const onOom = () => {
      if (lost) return;
      clearTimeout(fluidWarmTimer);
      renderer.disposed = true;
      lost = true;
      stopFrame();
      fail(new Error('Not enough graphics memory for this scene.'));
    };
    device.addEventListener('uncapturederror', (ev) => {
      if (typeof GPUOutOfMemoryError !== 'undefined' && ev.error instanceof GPUOutOfMemoryError) onOom();
    });
    if (device.__oom) { onOom(); return; }
    device.lost.then((info) => {
      if (lost) return;
      clearTimeout(fluidWarmTimer);
      renderer.disposed = true;
      lost = true;
      stopFrame();
      fail(new Error(`The GPU stopped (${info.message || info.reason}). Reload the page.`));
    });
    function frame() {
      rafId = 0;
      if (lost || captureMode || document.hidden) return;
      if (framesInFlight >= 2) {
        scheduleFrame();
        return;
      }
      if (pendingResize) {
        pendingResize = false;
        applyCanvasResolution();
      }
      const now = performance.now();
      const rawDtMs = now - prevRawMs;
      prevRawMs = now;
      const autoActive = settings.renderScale === 'Auto' && adaptiveEnabled && !settings.isPaused;
      const panicNext = autoGov.frame(rawDtMs, now, autoActive);
      if (panicNext >= 0) applyAutoLevel(panicNext);
      const deltaTime = wakeSkip ? (1 / 60) : Math.min((now - lastTime) / 1000, 0.05);
      wakeSkip = false;
      lastTime = now;

      processPendingPointerMove();
      camera.update(deltaTime);

      if (!settings.isPaused) {
        if (simulator.motherBounce > 0) {
          simulator.motherBounce = Math.max(0, simulator.motherBounce - deltaTime * 2.2 * settings.timeScale);
        }

        if (selectedIdx >= 0) {
          const v = blocks[selectedIdx].vel;
          if (Math.abs(v[0]) > 0.01 || Math.abs(v[1]) > 0.01 || Math.abs(v[2]) > 0.01) {
            v[0] *= 0.72;
            v[1] *= 0.72;
            v[2] *= 0.72;
            blocksDirty = true;
          }
        }
      }

      const hadBlocksDirty = blocksDirty;
      if (blocksDirty) syncBlocksToGpu();

      const hadUniformsDirty = renderUniformsDirty;
      const sceneDirty = uploadRenderUniforms(settings.fluidMode && !settings.isPaused);

      const needsFrame = !settings.isPaused
        || pausedRenderDirty
        || hadBlocksDirty
        || hadUniformsDirty
        || sceneDirty
        || !renderer.sceneCacheValid
        || (simulator.numParticles > 0 && !renderer.cullValid)
        || canvas.width !== renderer.texW
        || canvas.height !== renderer.texH;
      pausedRenderDirty = false;
      if (!needsFrame) {
        if (needsLoop()) scheduleFrame();
        else wakeSkip = true;
        return;
      }

      const profileCpuStart = profileEnabled ? performance.now() : 0;
      if (gpuProfiler) gpuProfiler.beginFrame();
      const commandEncoder = device.createCommandEncoder();
      renderer.prepareSceneCache(commandEncoder, sceneDirty);
      if (!settings.isPaused) {
        simulator.execute(commandEncoder, prepareCullHook, appendCullHook, probeCamHook, gpuProfiler);
      } else if (simulator.numParticles > 0 && (frameCameraChanged || !renderer.cullValid)) {
        renderer.executeCullStandalone(commandEncoder, simulator.numParticles, simulator.bufIdx, frameCameraChanged);
      }
      let queuedVisReadback = false;
      if (profileVisReadbackBuf && !profileVisPending && profileVisReadbackBuf.mapState === 'unmapped' && (now - profileLastVisCopyMs) >= 250) {
        commandEncoder.copyBufferToBuffer(renderer.bucketArgsBuffer, 0, profileVisReadbackBuf, 0, renderer.bucketArgsBuffer.size);
        profileVisPending = true;
        profileVisEpoch = profileEpoch;
        profileLastVisCopyMs = now;
        queuedVisReadback = true;
      }
      renderer.executeRender(context, commandEncoder, simulator.numParticles, simulator.duckCount, gpuProfiler);
      if (gpuProfiler) gpuProfiler.resolve(commandEncoder);
      device.queue.submit([commandEncoder.finish()]);
      const submitAt = (autoActive && framesInFlight === 0) ? performance.now() : 0;
      framesInFlight++;
      const submitted = device.queue.onSubmittedWorkDone();
      submitted.then(() => {
        framesInFlight--;
        if (submitAt) autoGov.noteIdle(performance.now() - submitAt, performance.now());
        if (!document.hidden && needsLoop()) scheduleFrame();
      }, () => { framesInFlight = Math.max(0, framesInFlight - 1); });
      if (gpuProfiler) {
        gpuProfiler.afterSubmit();
      }
      simulator.pollDuckStats();

      if (profileEnabled) {
        const tSubmit = performance.now();
        const cpuMs = tSubmit - profileCpuStart;
        profileState.cpuMs = cpuMs;
        profileState.cpuMsEma = profileState.cpuMsEma < 0 ? cpuMs : (profileState.cpuMsEma * 0.85 + cpuMs * 0.15);
        if (!profileGpuPending) {
          profileGpuPending = true;
          profileGpuSubmitMs = tSubmit;
          profileGpuEpoch = profileEpoch;
          submitted.then(onProfileGpuDone, onProfileGpuError);
        }
        if (queuedVisReadback) {
          profileVisReadbackBuf.mapAsync(GPUMapMode.READ).then(onProfileVisMapped, onProfileVisError);
        }
      }

      updateParticleCounter(now);
      if (!settings.isPaused) fpsFrames++;
      const fpsElapsed = now - fpsLastSampleMs;
      if (!settings.isPaused && fpsElapsed >= 500) {
        const fps = Math.round((fpsFrames * 1000) / fpsElapsed);
        profileState.fps = fps;
        if (fps !== lastFpsShown) {
          if (fpsBadgeEl) fpsBadgeEl.textContent = `${fps} FPS`;
          lastFpsShown = fps;
        }
        const winNext = autoGov.window(now, autoActive);
        if (winNext >= 0) applyAutoLevel(winNext);
        fpsFrames = 0;
        fpsLastSampleMs = now;
      }
      if (profileEnabled && profileHudEl && (now - profileLastHudMs) >= 250) {
        profileLastHudMs = now;
        const hwMs = profileState.hwGpuMsEma >= 0 ? profileState.hwGpuMsEma : profileState.gpuMsEma;
        const gpuStr = hwMs >= 0 ? `${hwMs.toFixed(2)}ms` : '--ms';
        const cpuStr = profileState.cpuMsEma >= 0 ? `${profileState.cpuMsEma.toFixed(1)}ms` : '--ms';
        const fpsStr = profileState.fps > 0 ? `${profileState.fps}` : '--';
        const visStr = profileState.visCount >= 0
          ? (profileState.visCount >= 1e6
            ? ` · vis ${(profileState.visCount / 1e6).toFixed(2)}M`
            : ` · vis ${Math.round(profileState.visCount / 1e3)}K`)
          : '';
        const scaleLabel = settings.renderScale === 'Auto' ? `Auto ${AUTO_LEVELS[autoGov.level].scale}x` : settings.renderScale;
        const nextHudText = `GPU ${gpuStr} · CPU ${cpuStr} · ${fpsStr} FPS · ${canvas.width}x${canvas.height} (${scaleLabel})${visStr} · ${vramTier} (${maxBufLabel} ${featTags})`;
        if (nextHudText !== lastProfileHudText) {
          profileHudEl.textContent = nextHudText;
          lastProfileHudText = nextHudText;
        }
      }
      if (needsLoop()) scheduleFrame();
      else wakeSkip = true;
    }

    started = true;
    applyCanvasResolution();
    if (!document.hidden) scheduleFrame();
    requestAnimationFrame(() => device.queue.onSubmittedWorkDone().then(window.loader.hide));
    const loadDat = window.__loadDat;
    delete window.__loadDat;
    if (window.dat) initGui();
    else if (loadDat) requestAnimationFrame(() => requestAnimationFrame(() => loadDat().then(initGui)));
    if (!startFluidMode) {
      fluidWarmTimer = setTimeout(() => {
        if (!lost && !captureMode && !document.hidden && !renderer.fluidInitialized) {
          renderer.ensureFluid().catch(() => {});
        }
      }, 1000);
    }
  } catch (error) {
    fail(error);
  }
}
