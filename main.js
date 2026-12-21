import { Camera } from './camera.js?v=20261216b';
import { MLSMPMSimulator } from './mls-mpm/mls-mpm.js?v=20261220';
import { FluidRenderer } from './render/fluidRender.js?v=20261220';
import { GpuProfiler } from './profiler.js?v=20261216b';
import { renderUniformsValues, renderUniformsViews, numParticlesMax } from './common.js?v=20261216b';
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
  { scale: 0.85, fastSmooth: false },
  { scale: 0.75, fastSmooth: true },
  { scale: 0.625, fastSmooth: true },
  { scale: 0.50, fastSmooth: true },
];

function normalizeRenderScale(raw) {
  if (raw === null || raw === undefined || raw === '') return '1.0x';
  const s = String(raw).trim().toLowerCase();
  if (s === 'auto') return 'Auto';
  if (s === '0.5' || s === '0.5x') return '0.5x';
  if (s === '0.75' || s === '0.75x') return '0.75x';
  if (s === '1' || s === '1.0' || s === '1.0x') return '1.0x';
  return '1.0x';
}

function computeCanvasBackingSize(canvas, device, gpuCaps, scaleMode, autoScale = 1.0) {
  const rawDpr = window.devicePixelRatio || 2.0;
  const maxSingleBuf = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
  const maxDim = device.limits.maxTextureDimension2D || 8192;
  const cssW = Math.max(1, canvas.clientWidth || window.innerWidth || 1);
  const cssH = Math.max(1, canvas.clientHeight || window.innerHeight || 1);
  let width, height;
  if (scaleMode === 'Auto') {
    const isDesktopReal = !gpuCaps.isFallback && !gpuCaps.isMobile;
    let effDpr, tierPx;
    if (maxSingleBuf >= 1073741824 && gpuCaps.subgroups && gpuCaps.f16 && isDesktopReal) {
      effDpr = Math.min(rawDpr, 3.0);
      tierPx = 16.0e6;
    } else if (maxSingleBuf >= 268435456 && (gpuCaps.subgroups || gpuCaps.f16) && isDesktopReal) {
      effDpr = Math.min(rawDpr, 2.0);
      tierPx = 4.5e6;
    } else {
      effDpr = Math.min(rawDpr, 1.5);
      tierPx = gpuCaps.isMobile ? 1.5e6 : 2.5e6;
    }
    let scale = 1.0;
    const uncappedPx = (effDpr * cssW) * (effDpr * cssH);
    if (uncappedPx > tierPx) scale = Math.sqrt(tierPx / uncappedPx);
    width = Math.max(1, Math.min(maxDim, Math.round(effDpr * scale * cssW)));
    height = Math.max(1, Math.min(maxDim, Math.round(effDpr * scale * cssH)));
    if (autoScale < 1.0) {
      width = Math.max(Math.min(width, 256), Math.round(width * autoScale));
      height = Math.max(Math.min(height, 256), Math.round(height * autoScale));
    }
  } else {
    const effDpr = Math.min(rawDpr, 3.0);
    const scale = scaleMode === '0.75x' ? 0.75 : (scaleMode === '0.5x' ? 0.5 : 1.0);
    width = Math.max(1, Math.min(maxDim, Math.round(effDpr * scale * cssW)));
    height = Math.max(1, Math.min(maxDim, Math.round(effDpr * scale * cssH)));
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

class WebGPUUnavailableError extends Error {
  constructor(message) {
    super(message);
    this.name = 'WebGPUUnavailableError';
  }
}

function showFallback(reason) {
  document.body.classList.add('fallback-mode');
  const errEl = document.getElementById('error-message');
  if (errEl) errEl.style.display = 'none';
  const reasonEl = document.getElementById('fallback-reason');
  if (reasonEl && reason) reasonEl.textContent = reason;
  const video = document.getElementById('fallback-video');
  if (video) {
    if (!video.getAttribute('src') && video.dataset.src) {
      video.setAttribute('src', video.dataset.src);
    }
    video.autoplay = true;
    video.muted = true;
    video.play().catch(() => {});
  }
}

async function init() {
  const canvas = document.querySelector('canvas');
  const userAgent = navigator.userAgent.toLowerCase();
  const isZen = userAgent.includes('zen');
  const isFirefoxFamily = userAgent.includes('firefox') || isZen;

  if (!navigator.gpu) {
    if (isZen) {
      throw new WebGPUUnavailableError('Zen Browser does not expose WebGPU for this demo.');
    }
    if (isFirefoxFamily) {
      throw new WebGPUUnavailableError('This Firefox-based browser is not exposing WebGPU.');
    }
    throw new WebGPUUnavailableError('WebGPU is not supported in this browser.');
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new WebGPUUnavailableError('No WebGPU adapter is available in this session.');

  const minGridBytes = 63058416;
  if (adapter.limits.maxBufferSize < minGridBytes || adapter.limits.maxStorageBufferBindingSize < minGridBytes) {
    throw new WebGPUUnavailableError(`GPU buffer limits are below the ${(minGridBytes / 1048576).toFixed(0)} MiB grid requirement.`);
  }

  const urlParams = new URLSearchParams(window.location.search);
  const allowSubgroups = urlParams.get('subgroups') !== '0';
  const allowF16 = urlParams.get('f16') !== '0';
  const profileEnabled = urlParams.get('profile') === '1';
  const requiredFeatures = [];
  if (allowSubgroups && adapter.features.has('subgroups')) requiredFeatures.push('subgroups');
  if (allowF16 && adapter.features.has('shader-f16')) requiredFeatures.push('shader-f16');
  if (adapter.features.has('indirect-first-instance')) requiredFeatures.push('indirect-first-instance');
  if (profileEnabled && adapter.features.has('timestamp-query')) requiredFeatures.push('timestamp-query');

  const coreLimitDefaults = {
    maxBufferSize: 268435456,
    maxStorageBufferBindingSize: 134217728,
    maxStorageBuffersPerShaderStage: 8,
    maxStorageTexturesPerShaderStage: 4,
    maxStorageTexturesPerBindGroup: 4,
    maxComputeWorkgroupStorageSize: 16384,
  };
  const requiredLimits = {};
  for (const [key, defaultVal] of Object.entries(coreLimitDefaults)) {
    const adapterVal = adapter.limits[key];
    if (typeof adapterVal === 'number' && adapterVal > defaultVal) {
      requiredLimits[key] = key === 'maxComputeWorkgroupStorageSize' ? Math.min(adapterVal, 32768) : adapterVal;
    }
  }
  if ((adapter.limits.maxStorageBuffersPerShaderStage ?? 8) < 9) {
    throw new WebGPUUnavailableError('GPU adapter requires at least 9 storage buffers per shader stage.');
  }

  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits,
  });
  device.addEventListener('uncapturederror', (ev) => {
    const msg = ev.error?.message || String(ev.error);
    console.error('[WebGPU]', msg);
    window.__wgpuErrors = window.__wgpuErrors || [];
    if (window.__wgpuErrors.length < 6) window.__wgpuErrors.push(msg);
  });

  const sgMin = adapter.info?.subgroupMinSize ?? 0;
  const sgMax = adapter.info?.subgroupMaxSize ?? 0;
  const hasSubgroups = device.features.has('subgroups');
  const wgslLang = navigator.gpu.wgslLanguageFeatures;
  const hasSubgroupId = hasSubgroups && (wgslLang?.has('subgroup_id') ?? false);
  const hasSubgroupUniformity = hasSubgroups && (wgslLang?.has('subgroup_uniformity') ?? false);
  const gpuCaps = {
    subgroups: hasSubgroups && sgMin >= 4 && sgMax <= 128,
    subgroupsMax32: hasSubgroups && sgMin >= 4 && sgMax <= 32,
    subgroupsScan256: hasSubgroupId && sgMin >= 16 && sgMax <= 128,
    hasSubgroupId,
    hasSubgroupUniformity,
    f16: device.features.has('shader-f16'),
    timestampQuery: device.features.has('timestamp-query'),
    transientAttachment: 'TRANSIENT_ATTACHMENT' in GPUTextureUsage ? GPUTextureUsage.TRANSIENT_ATTACHMENT : 0,
    isFallback: !!(adapter.info?.isFallbackAdapter || adapter.isFallbackAdapter),
    isMobile: (navigator.maxTouchPoints > 1) && Math.min(window.screen.width, window.screen.height) <= 900,
    sgMin,
    sgMax,
  };

  const context = canvas.getContext('webgpu');
  if (!context) throw new WebGPUUnavailableError('WebGPU canvas context is unavailable.');

  const initialRenderScale = normalizeRenderScale(urlParams.get('scale'));
  const initSize = computeCanvasBackingSize(canvas, device, gpuCaps, initialRenderScale);
  canvas.width = initSize.width;
  canvas.height = initSize.height;

  const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format: presentationFormat, alphaMode: 'opaque' });

  return { canvas, device, presentationFormat, context, gpuCaps, urlParams, profileEnabled, initialRenderScale };
}

// Reusable scratch buffers for zero-GC raycasting
const _rayRo = [0, 0, 0];
const _rayRd = [0, 0, 0];
const _motherCenter = [0, 0, 0];
const _hitPos = [0, 0, 0];
const _planeOut = { x: 0, s: 0 };
const _pickOut = { idx: -1, hitMother: false };
const _snapOut = { x: 0, s: 0, pos: [0, 0, 0] };

function computeSimRayInto(rect, clientX, clientY, outRo, outRd) {
  const u = (clientX - rect.left) / rect.width;
  const v = (clientY - rect.top) / rect.height;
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

function raySphereIntersect(ro, rd, center, radius) {
  const ocx = ro[0] - center[0];
  const ocy = ro[1] - center[1];
  const ocz = ro[2] - center[2];
  const b = ocx * rd[0] + ocy * rd[1] + ocz * rd[2];
  const c = ocx * ocx + ocy * ocy + ocz * ocz - radius * radius;
  const disc = b * b - c;
  if (disc < 0) return -1;
  const t = -b - Math.sqrt(disc);
  return t > 0 ? t : (-b + Math.sqrt(disc));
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

async function main() {
  const waitStart = performance.now();
  while (!window.dat && performance.now() - waitStart < 3000) {
    await new Promise(resolve => setTimeout(resolve, 50));
  }

  try {
    const { canvas, device, presentationFormat, context, gpuCaps, urlParams, profileEnabled, initialRenderScale } = await init();
    const alpine = urlParams.get('scene') === 'alpine';
    const demoMode = alpine || urlParams.get('demo') === '1';
    if (demoMode) document.body.classList.add('demo-mode');
    const fpsBadgeEl = document.getElementById('fps-badge');
    const profileHudEl = document.getElementById('profile-hud');
    let fpsFrames = 0;
    let fpsLastSampleMs = performance.now();
    let lastFpsShown = -1;

    const canvasElement = document.getElementById('fluidCanvas');
    let canvasRect = canvasElement.getBoundingClientRect();
    const fov = (alpine ? 58 : 45) * Math.PI / 180;

    renderUniformsViews.texel_size.set([1.0 / canvas.width, 1.0 / canvas.height]);
    renderUniformsViews.fluid_params.set([1.0, 0.30, 1.0, 0.0]);

    const maxSingleBuf = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
    const gpuMaxCap = Math.min(numParticlesMax, Math.floor(maxSingleBuf / 16) & ~3);
    const minCap = Math.min(50000, gpuMaxCap) & ~3;
    const paramParticles = parseInt(urlParams.get('particles') || '', 10);
    const requestedParticles = alpine ? numParticlesMax : Number.isFinite(paramParticles) ? paramParticles : RIVER_CONFIG.particles;
    const finalParticles = Math.max(minCap, Math.min(gpuMaxCap, requestedParticles)) & ~3;
    if (alpine && finalParticles < requestedParticles) throw new WebGPUUnavailableError('The alpine scene needs 256 MB storage buffers.');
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
    vramSafeCap = Math.max(vramSafeCap, finalParticles) & ~3;

    // 500K-16M parity: radius ~ density^(-1/3) on the 0.01 slider grid (1.24 @ 500K, 0.98 @ 1M, 0.78 @ 2M,
    // 0.68 @ 3M, 0.62 @ 4M, 0.57 @ 5M, 0.54 @ 6M, 0.49 @ 8M, 0.46 @ 10M, 0.43 @ 12M, 0.39 @ 16M), per-splat thickness ~ density^(1/6)
    const densityScale = particleCapacity / 2000000;
    const densityInvCbrt = Math.pow(densityScale, -1 / 3);
    const paramRadius = parseFloat(urlParams.get('radius') || '');
    const particleRadius = Number.isFinite(paramRadius) && paramRadius > 0
      ? Math.max(0.25, Math.min(1.8, paramRadius))
      : Math.max(0.25, Math.min(1.8, Math.round(0.78 * densityInvCbrt * 100) / 100));
    const particleDiameter = 2 * particleRadius;
    const fluidRadius = Math.max(0.80 * densityInvCbrt, particleRadius * 1.50);
    renderUniformsViews.sphere_size[0] = fluidRadius;
    renderUniformsViews.sphere_size[1] = particleRadius;
    renderUniformsViews.absorption[0] = Math.pow(densityScale, 1 / 6);

    const packedPositions = alpine || urlParams.get('pos64') !== '0';
    const posStride = packedPositions ? 8 : 16;
    const posBuffer = device.createBuffer({
      label: `position + speed buffer (${posStride}B)`,
      size: posStride * particleCapacity,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const velCmatBuffer = device.createBuffer({
      label: 'unified packed vel + APIC C buffer (16B)',
      size: 16 * particleCapacity,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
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
      device.queue.onSubmittedWorkDone().then(() => oldBuffer.destroy());
      return true;
    }

    const paramMaxChunk = parseInt(urlParams.get('maxChunk') || '', 10);
    const paramP2G2Wg = parseInt(urlParams.get('p2g2Wg') || '', 10);
    const paramP2G2Run = parseInt(urlParams.get('p2g2Run') || '', 10);
    const paramP2G1Wg = parseInt(urlParams.get('p2g1Wg') || '', 10);
    const simOpts = {
      alpine,
      maxChunkParticles: (paramMaxChunk === 1024 || paramMaxChunk === 2048 || paramMaxChunk === 4096) ? paramMaxChunk : undefined,
      p2g2Quad: urlParams.has('p2g2Quad') ? (urlParams.get('p2g2Quad') !== '0') : undefined,
      p2g2Wg: (paramP2G2Wg === 128 || paramP2G2Wg === 256) ? paramP2G2Wg : undefined,
      p2g2Run: [0, 8, 16, 32].includes(paramP2G2Run) ? paramP2G2Run : undefined,
      p2g1Wg: (paramP2G1Wg === 128 || paramP2G1Wg === 256) ? paramP2G1Wg : undefined,
      packedPositions,
    };
    const simulator = new MLSMPMSimulator(
      posBuffer, velCmatBuffer, blockBuffer, duckBuffer,
      particleDiameter, device, BOX_WIDTH, BOX_HEIGHT, BOX_DEPTH, particleCapacity, gpuCaps, simOpts
    );
    await simulator.initialize();

    const renderer = new FluidRenderer(
      device, canvas, presentationFormat, particleRadius, fov,
      simulator.posBufs, renderUniformBuffer, blockBuffer, duckBuffer, gpuCaps,
      simulator.cellVelF16Buffer, BOX_WIDTH, BOX_HEIGHT, BOX_DEPTH,
      {
        activeBinsBuffer: simulator.activeBinsBuffer,
        renderBinBoundsBuffer: simulator.renderBinBoundsBuffer,
        b6IndirectBuffer: simulator.b6IndirectBuffer,
        maxActiveBins: simulator.maxActiveBins,
        groupPermBuffer: simulator.groupPermBuffer,
        particleCapacity: simulator.particleCapacity,
      },
      {
        alpine,
        highQuality: demoMode,
        depthCopy: urlParams.get('depthCopy') === '1',
        packedPositions: simulator.packedPositions ?? packedPositions,
        thickStride: parseInt(urlParams.get('thickStride') || '', 10) || 0,
      }
    );
    await renderer.initialize();
    simulator.setVisBuffers(renderer.visBitsBufs);

    const paramSort = parseInt(urlParams.get('sortInterval') || '', 10);
    if (Number.isFinite(paramSort) && paramSort >= 1 && paramSort <= 6) {
      simulator.sortInterval = paramSort;
    }

    if (alpine) {
      window.addEventListener('resize', () => {
        const size = computeCanvasBackingSize(canvas, device, gpuCaps, initialRenderScale);
        canvas.width = size.width;
        canvas.height = size.height;
        renderer.invalidateCull();
      });
      const { startAlpine } = await import('./alpine.js');
      return await startAlpine({ simulator, renderer, canvas, context, blockBuffer, renderUniformBuffer, fov, urlParams });
    }

    const camera = new Camera(canvasElement);

    const boxSize = [BOX_WIDTH, BOX_HEIGHT, BOX_DEPTH];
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
    let autoLevel = 0;
    let autoWarmupFrames = 0;
    let frameMsEma = -1;
    let slowWindows = 0;
    let fastWindows = 0;
    let lastAutoStepMs = 0;
    let skipNextRawSample = true;

    function resetAutoGovernor() {
      slowWindows = 0;
      fastWindows = 0;
      frameMsEma = -1;
      autoWarmupFrames = 0;
      skipNextRawSample = true;
    }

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
        particleCounterEl.textContent = demoMode
          ? `${p.toLocaleString()} particles · WebGPU MLS-MPM`
          : `${p.toLocaleString()} particles · ${babyDucks} ducks`;
      }
    }

    function applySlope(newDeg) {
      slopeDeg = Math.max(MIN_SLOPE_DEG, Math.min(MAX_SLOPE_DEG, newDeg));
      flumeTrig = slopeTrig(slopeDeg);
      simulator.flumeCos = flumeTrig.cos;
      simulator.flumeSin = flumeTrig.sin;
      for (const b of blocks) {
        fromFlumeLocalInto(b.x, 0.0, b.s, flumeTrig, b.pos);
      }
      blocksDirty = true;
      sceneVisualDirty = true;
      renderer.invalidateCull();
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
      const target = [cam.target[0], cam.target[1], cam.target[2] + renderUniformsViews.render_z_offset[0]];
      camera.reset(canvasElement, cam.distance, target, fov, cam.xTheta, cam.yTheta);
    }

    // Reset River (R) preserves all wood planks right where you built them
    function resetRiverOnly() {
      duckSpawnCounter = 12;

      renderUniformsViews.box_size.set(boxSize);
      renderUniformsViews.box_anchor_z[0] = BOX_DEPTH;
      renderUniformsViews.render_z_offset[0] = -BOX_DEPTH * 0.5;
      renderUniformsViews.scene_id[0] = demoMode ? 9 : 7;
      renderUniformsViews.sim_time[0] = 0;
      renderUniformsDirty = true;

      for (const b of blocks) {
        b.vel[0] = 0; b.vel[1] = 0; b.vel[2] = 0;
      }

      simulator.flumeCos = flumeTrig.cos;
      simulator.flumeSin = flumeTrig.sin;
      simulator.resetRiver(RIVER_CONFIG, boxSize);
      simulator.uploadDucks(createInitialDucks(12, slopeDeg));
      renderer.invalidateCull();
      renderer.invalidateBins();
      syncBlocksToGpu();
      resetAutoGovernor();
      updateAddParticlesLabel();
      updateParticleCounter(performance.now(), true);
    }

    function resetBlocksOnly() {
      blocks = createDefaultBlocks(slopeDeg);
      hoveredIdx = -1;
      selectedIdx = -1;
      blocksDirty = true;
      sceneVisualDirty = true;
      renderer.invalidateCull();
      syncBlocksToGpu();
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
    }

    let addParticlesCtrl = null;
    function updateAddParticlesLabel() {
      if (!addParticlesCtrl) return;
      if (simulator.targetParticles >= vramSafeCap) {
        addParticlesCtrl.name(`Max Particles (${(vramSafeCap / 1e6).toFixed(0)}M)`);
      } else {
        addParticlesCtrl.name('Add 1M Particles (A)');
      }
    }

    function triggerAddParticles(delta = 1000000) {
      const add = Math.min(delta, vramSafeCap - simulator.targetParticles) & ~3;
      if (add <= 0) {
        updateAddParticlesLabel();
        return 0;
      }
      const needed = simulator.targetParticles + add;
      if (needed > simulator.particleCapacity) {
        if (!simulator.growCapacity(needed)) {
          updateAddParticlesLabel();
          return 0;
        }
        renderer.setParticleBuffers(
          simulator.posBufs,
          simulator.cellVelF16Buffer,
          {
            activeBinsBuffer: simulator.activeBinsBuffer,
            renderBinBoundsBuffer: simulator.renderBinBoundsBuffer,
            b6IndirectBuffer: simulator.b6IndirectBuffer,
            maxActiveBins: simulator.maxActiveBins,
            groupPermBuffer: simulator.groupPermBuffer,
            particleCapacity: simulator.particleCapacity,
          },
          simulator.particleCapacity,
        );
        simulator.setVisBuffers(renderer.visBitsBufs);
      }
      const added = simulator.queueCannonBurst(add);
      if (added > 0) resetAutoGovernor();
      if (settings.isPaused) {
        settings.isPaused = false;
        pauseCtrl?.updateDisplay();
      }
      updateAddParticlesLabel();
      updateParticleCounter(performance.now(), true);
      return added;
    }

    function snapAndPlaceBlock(idx, rawX, rawS) {
      const a = blocks[idx];
      for (const b of blocks) b.snapped = 0;

      let x = rawX;
      let s = rawS;
      let snappedPartner = -1;
      let bestSnapDist = 14.0;

      for (let j = 0; j < blocks.length; j++) {
        if (j === idx) continue;
        const b = blocks[j];

        const dsEnd = Math.abs(rawS - b.s);
        if (dsEnd < 11.5) {
          const rightSnapX = b.x + b.halfX + a.halfX;
          const dRight = Math.hypot(rawX - rightSnapX, dsEnd);
          if (dRight < bestSnapDist) {
            bestSnapDist = dRight;
            x = rightSnapX;
            s = b.s;
            snappedPartner = j;
          }
          const leftSnapX = b.x - b.halfX - a.halfX;
          const dLeft = Math.hypot(rawX - leftSnapX, dsEnd);
          if (dLeft < bestSnapDist) {
            bestSnapDist = dLeft;
            x = leftSnapX;
            s = b.s;
            snappedPartner = j;
          }
        }

        const dxAlign = Math.abs(rawX - b.x);
        if (dxAlign < 8.0) {
          const backSnapS = b.s - b.halfZ - a.halfZ;
          const dBack = Math.hypot(dxAlign, rawS - backSnapS);
          if (dBack < bestSnapDist * 0.85) {
            bestSnapDist = dBack;
            x = b.x;
            s = backSnapS;
            snappedPartner = j;
          }
          const frontSnapS = b.s + b.halfZ + a.halfZ;
          const dFront = Math.hypot(dxAlign, rawS - frontSnapS);
          if (dFront < bestSnapDist * 0.85) {
            bestSnapDist = dFront;
            x = b.x;
            s = frontSnapS;
            snappedPartner = j;
          }
        }
      }

      const leftEdgeX = FLUME_CENTER_X - FLUME_HALF_W + a.halfX;
      const rightEdgeX = FLUME_CENTER_X + FLUME_HALF_W - a.halfX;
      if (snappedPartner < 0) {
        if (Math.abs(x - leftEdgeX) < 6.0) x = leftEdgeX;
        else if (Math.abs(x - rightEdgeX) < 6.0) x = rightEdgeX;
      }

      const minX = FLUME_CENTER_X - FLUME_HALF_W + a.halfX;
      const maxX = FLUME_CENTER_X + FLUME_HALF_W - a.halfX;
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

      _snapOut.x = x;
      _snapOut.s = s;
      _snapOut.pos[0] = x;
      _snapOut.pos[1] = FLUME_MID_Y - s * flumeTrig.sin;
      _snapOut.pos[2] = FLUME_MID_Z + s * flumeTrig.cos;
      return _snapOut;
    }

    function pickTargetInto(clientX, clientY) {
      computeSimRayInto(canvasRect, clientX, clientY, _rayRo, _rayRd);
      _motherCenter[0] = FLUME_CENTER_X;
      _motherCenter[1] = waterfallLipY(flumeTrig) + WATERFALL_BACK_WALL_H + 12.2;
      _motherCenter[2] = flumeTrig.topZ - 21.0;
      const tMother = raySphereIntersect(_rayRo, _rayRd, _motherCenter, 17.0);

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
      _hitPos[0] = ro[0] + rd[0] * t;
      _hitPos[1] = ro[1] + rd[1] * t;
      _hitPos[2] = ro[2] + rd[2] * t;
      const dy = _hitPos[1] - FLUME_MID_Y;
      const dz = _hitPos[2] - FLUME_MID_Z;
      _planeOut.x = _hitPos[0];
      _planeOut.s = -dy * flumeTrig.sin + dz * flumeTrig.cos;
      return _planeOut;
    }

    function cancelBlockInteraction() {
      pendingMove = false;
      let blockVisualChanged = false;
      if (selectedIdx >= 0) {
        blocks[selectedIdx].vel[0] = 0;
        blocks[selectedIdx].vel[1] = 0;
        blocks[selectedIdx].vel[2] = 0;
        for (const b of blocks) b.snapped = 0;
        selectedIdx = -1;
        blockVisualChanged = true;
      }
      if (hoveredIdx >= 0) {
        hoveredIdx = -1;
        blockVisualChanged = true;
      }
      hoveringMother = false;
      canvasElement.classList.remove('dragging-cam', 'dragging-ob', 'hover-ob');
      if (blockVisualChanged) {
        blocksDirty = true;
        sceneVisualDirty = true;
      }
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
          const res = snapAndPlaceBlock(selectedIdx, hit.x + dragOffsetX, hit.s + dragOffsetS);
          let newSnapMask = 0;
          for (let j = 0; j < blocks.length; j++) if (blocks[j].snapped) newSnapMask |= (1 << j);
          const posChanged = res.pos[0] !== ox || res.pos[1] !== oy || res.pos[2] !== oz;
          const snapChanged = newSnapMask !== oldSnapMask;
          b.x = res.x;
          b.s = res.s;
          b.pos[0] = res.pos[0];
          b.pos[1] = res.pos[1];
          b.pos[2] = res.pos[2];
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
          canvasElement.classList.toggle('hover-ob', pick.idx >= 0 || pick.hitMother);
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
        canvasElement.classList.add('dragging-cam');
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
        canvasElement.classList.add('dragging-ob');
        canvasElement.classList.remove('hover-ob');
        blocksDirty = true;
        sceneVisualDirty = true;
        syncBlocksToGpu();
        return true;
      }
      canvasElement.classList.add('dragging-cam');
      return false;
    };

    canvasElement.addEventListener('mousemove', (event) => {
      pendingClientX = event.clientX;
      pendingClientY = event.clientY;
      pendingMove = true;
    });

    window.addEventListener('mouseup', () => {
      pendingMove = false;
      canvasElement.classList.remove('dragging-cam', 'dragging-ob');
      if (selectedIdx >= 0) {
        blocks[selectedIdx].vel[0] = 0;
        blocks[selectedIdx].vel[1] = 0;
        blocks[selectedIdx].vel[2] = 0;
        for (const b of blocks) b.snapped = 0;
        selectedIdx = -1;
        blocksDirty = true;
        sceneVisualDirty = true;
      }
    });

    window.addEventListener('blur', cancelBlockInteraction);

    let savedNormalScale = 1.0;
    let timeScaleCtrl = null;
    let fluidModeCtrl = null;
    let renderScaleCtrl = null;
    let fastSmoothCtrl = null;
    let particleRadiusCtrl = null;

    const isDesktopReal = !gpuCaps.isFallback && !gpuCaps.isMobile;
    const vramTier = (maxSingleBuf >= 1073741824 && gpuCaps.subgroups && gpuCaps.f16 && isDesktopReal)
      ? 'High'
      : (maxSingleBuf >= 268435456 && (gpuCaps.subgroups || gpuCaps.f16) && isDesktopReal ? 'Mid' : 'Compact');
    const maxBufLabel = maxSingleBuf >= 1073741824
      ? `${(maxSingleBuf / 1073741824).toFixed(1)}G`
      : `${Math.round(maxSingleBuf / 1048576)}M`;
    const featTags = [
      gpuCaps.subgroups ? 'sg' : null,
      gpuCaps.f16 ? 'f16' : null,
      gpuCaps.timestampQuery ? 'ts' : null,
    ].filter(Boolean).join('+') || 'core';

    const passTimingEnabled = profileEnabled && urlParams.get('passTiming') === '1';
    const gpuProfiler = profileEnabled ? new GpuProfiler(device, true, passTimingEnabled) : null;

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

    let profileGpuPending = false;
    let profileVisReadbackBuf = null;
    let profileVisPending = false;
    let profileLastVisCopyMs = 0;
    let profileLastHudMs = 0;
    if (profileEnabled) {
      if (profileHudEl) {
        profileHudEl.style.display = 'block';
        const scaleLabel = initialRenderScale === 'Auto' ? `Auto ${AUTO_LEVELS[autoLevel].scale}x` : initialRenderScale;
        profileHudEl.textContent = `GPU --ms · -- FPS · ${canvas.width}x${canvas.height} (${scaleLabel}) · ${vramTier} (${maxBufLabel} ${featTags})`;
      }
      if (renderer.bucketArgsBuffer && (renderer.bucketArgsBuffer.usage & GPUBufferUsage.COPY_SRC)) {
        profileVisReadbackBuf = device.createBuffer({
          label: 'profile visible count readback',
          size: renderer.bucketArgsBuffer.size,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
      }
    }

    function applyFluidMode(on) {
      const enabled = !!on;
      settings.fluidMode = enabled;
      renderer.setRenderMode(enabled ? 'fluid' : 'particles');
      renderUniformsViews.fluid_style[0] = enabled ? 1 : 0;
      renderUniformsDirty = true;
      renderer.invalidateCull();
      if (!enabled && settings.renderScale === 'Auto' && autoLevel > 0) {
        applyAutoLevel(0, performance.now());
      }
      resetAutoGovernor();
    }

    function applyCanvasResolution() {
      canvasRect = canvasElement.getBoundingClientRect();
      const autoScale = settings.renderScale === 'Auto' ? AUTO_LEVELS[autoLevel].scale : 1.0;
      const { width: newW, height: newH } = computeCanvasBackingSize(canvas, device, gpuCaps, settings.renderScale, autoScale);
      if (newW !== canvas.width || newH !== canvas.height) {
        canvas.width = newW;
        canvas.height = newH;
        renderUniformsViews.texel_size.set([1.0 / newW, 1.0 / newH]);
        camera.setProjection(canvasElement, fov);
        renderUniformsDirty = true;
        sceneVisualDirty = true;
        renderer.invalidateCull();
        profileState.width = newW;
        profileState.height = newH;
      }
    }

    function applyAutoLevel(nextLevel, nowMs) {
      autoLevel = nextLevel;
      const lvl = AUTO_LEVELS[autoLevel];
      profileState.autoLevel = autoLevel;
      profileState.autoScale = lvl.scale;
      if (!userTouchedFastSmooth && settings.fastSmooth !== lvl.fastSmooth) {
        applyFastSmooth(lvl.fastSmooth);
        if (fastSmoothCtrl) fastSmoothCtrl.updateDisplay();
      }
      applyCanvasResolution();
      slowWindows = 0;
      fastWindows = 0;
      frameMsEma = -1;
      autoWarmupFrames = 0;
      skipNextRawSample = true;
      lastAutoStepMs = nowMs;
    }

    function applyRenderScale(mode) {
      const next = normalizeRenderScale(mode);
      settings.renderScale = next;
      profileState.renderScale = next;
      autoLevel = 0;
      profileState.autoLevel = 0;
      profileState.autoScale = AUTO_LEVELS[0].scale;
      resetAutoGovernor();
      if (!userTouchedFastSmooth) {
        applyFastSmooth(false);
        if (fastSmoothCtrl) fastSmoothCtrl.updateDisplay();
      }
      applyCanvasResolution();
    }

    function applyFastSmooth(on) {
      const enabled = !!on;
      settings.fastSmooth = enabled;
      renderer.setFastSmooth?.(enabled);
      pausedRenderDirty = true;
    }

    function applyTimeScale(val) {
      const clamped = Math.max(0.05, Math.min(1.0, val));
      settings.timeScale = clamped;
      simulator.timeScale = clamped;
      blocksDirty = true;
    }

    function applyParticleRadius(r) {
      const clamped = Math.max(0.25, Math.min(1.8, r));
      settings.particleRadius = clamped;
      const fluidRadius = Math.max(0.80 * densityInvCbrt, clamped * 1.50);
      renderUniformsViews.sphere_size[0] = fluidRadius;
      renderUniformsViews.sphere_size[1] = clamped;
      renderUniformsDirty = true;
      renderer.invalidateCull();
    }

    let lastLightCos = NaN;
    let lastLightSin = NaN;
    function applyLighting() {
      const rad = settings.lightAngle * Math.PI / 180.0;
      const ca = Math.cos(rad);
      const sa = Math.sin(rad);
      renderUniformsViews.fluid_params.set([
        settings.lightIntensity,
        settings.rimGlow,
        ca,
        sa,
      ]);
      renderUniformsDirty = true;
      if (ca !== lastLightCos || sa !== lastLightSin) {
        lastLightCos = ca;
        lastLightSin = sa;
        sceneVisualDirty = true;
      }
    }

    const startFluidMode = urlParams.get('mode') === 'fluid';
    const startFastSmooth = urlParams.get('fastSmooth') === '1';
    const settings = {
      fluidMode: startFluidMode,
      addParticles: () => triggerAddParticles(1000000),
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
      resetRiver: () => resetRiverOnly(),
      resetBlocks: () => resetBlocksOnly(),
      isPaused: false,
      cameraMode: 'orbit',
      flySpeed: camera.flyBaseSpeed,
      resetView: () => resetCameraView(),
    };
    if (startFluidMode) applyFluidMode(true);
    if (startFastSmooth) applyFastSmooth(true);

    let pauseCtrl = null;
    let movableBlocksCtrl = null;
    let slopeCtrl = null;
    let cameraModeCtrl = null;
    let flySpeedCtrl = null;
    const flySpeedEl = document.getElementById('fly-speed');
    const flyHintEl = document.getElementById('fly-hint');
    const crosshairEl = document.getElementById('crosshair');
    let flyLockErrorText = '';
    let flyLockErrorTimer = 0;

    function syncFlyHud() {
      const inFly = camera.mode === 'fly';
      const locked = inFly && camera.isLocked;
      canvasElement.classList.toggle('fly-unlocked', inFly && !locked);
      canvasElement.classList.toggle('fly-locked', locked);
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
      if (cameraModeCtrl) cameraModeCtrl.updateDisplay();
      syncFlyHud();
      requestAnimationFrame(() => camera.focusCanvas());
    }

    function applyMovableBlocks(on) {
      settings.movableBlocks = !!on;
      if (settings.movableBlocks && camera.mode === 'fly') {
        applyCameraMode('orbit');
      }
      if (!settings.movableBlocks) cancelBlockInteraction();
    }

    camera.onStateChange = () => {
      if (camera.isLocked) flyLockErrorText = '';
      settings.flySpeed = Math.round(camera.flyBaseSpeed);
      if (flySpeedCtrl) flySpeedCtrl.updateDisplay();
      syncFlyHud();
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
      computeSimRayInto(canvasRect, cx, cy, _rayRo, _rayRd);
      _motherCenter[0] = FLUME_CENTER_X;
      _motherCenter[1] = waterfallLipY(flumeTrig) + WATERFALL_BACK_WALL_H + 12.2;
      _motherCenter[2] = flumeTrig.topZ - 21.0;
      if (raySphereIntersect(_rayRo, _rayRd, _motherCenter, 17.0) > 0) {
        simulator.motherBounce = 1.0;
        triggerDropDuckFlock(8);
      }
    };

    if (window.dat) {
      const gui = new window.dat.GUI({ width: 235 });
      fluidModeCtrl = gui.add(settings, 'fluidMode').name('Fluid Render (F)').onChange(v => { applyFluidMode(v); camera.focusCanvas(); });
      addParticlesCtrl = gui.add(settings, 'addParticles').name('Add 1M Particles (A)');
      renderScaleCtrl = gui.add(settings, 'renderScale', ['1.0x', 'Auto', '0.75x', '0.5x']).name('Render Scale').onChange(v => { applyRenderScale(v); camera.focusCanvas(); });
      fastSmoothCtrl = gui.add(settings, 'fastSmooth').name('Fast Smooth').onChange(v => { userTouchedFastSmooth = true; applyFastSmooth(v); camera.focusCanvas(); });
      movableBlocksCtrl = gui.add(settings, 'movableBlocks').name('Move Blocks (M)').onChange(v => { applyMovableBlocks(v); camera.focusCanvas(); });
      slopeCtrl = gui.add(settings, 'slope', MIN_SLOPE_DEG, MAX_SLOPE_DEG, 0.5).name('Slope (°)').onChange(v => applySlope(v));
      timeScaleCtrl = gui.add(settings, 'timeScale', 0.05, 1.0, 0.05).name('Slow Mode (S)').onChange(v => applyTimeScale(v));
      particleRadiusCtrl = gui.add(settings, 'particleRadius', 0.30, 1.60, 0.01).name('Particle Radius').onChange(v => applyParticleRadius(v));
      gui.add(settings, 'lightIntensity', 0.30, 2.00, 0.05).name('Light Intensity').onChange(() => applyLighting());
      gui.add(settings, 'rimGlow', 0.00, 1.50, 0.05).name('Rim Glow').onChange(() => applyLighting());
      gui.add(settings, 'lightAngle', -180, 180, 5).name('Light Angle (°)').onChange(() => applyLighting());
      gui.add(settings, 'spawnDucks').name('Spawn Ducks (U)');
      gui.add(settings, 'resetRiver').name('Reset River (R)');
      gui.add(settings, 'resetBlocks').name('Reset Wood Planks');
      pauseCtrl = gui.add(settings, 'isPaused').name('Pause (P)').onChange((paused) => {
        if (paused) cancelBlockInteraction();
        else resetAutoGovernor();
        camera.focusCanvas();
      });
      cameraModeCtrl = gui.add(settings, 'cameraMode', { 'Orbit': 'orbit', 'Free Fly': 'fly' }).name('Camera (V)').onChange(v => applyCameraMode(v));
      flySpeedCtrl = gui.add(settings, 'flySpeed', 10, 400, 5).name('Fly Speed').onChange(v => {
        camera.setFlySpeed(v);
        camera.focusCanvas();
      });
      gui.add(settings, 'resetView').name('Reset View');
    }

    document.addEventListener('keydown', (event) => {
      const tgt = event.target;
      const isTextInput = tgt && tgt.tagName === 'INPUT' && tgt.type !== 'checkbox' && tgt.type !== 'button' && tgt.type !== 'range';
      if (!camera.isLocked && isTextInput) return;
      if (event.code === 'KeyF') {
        if (event.repeat) return;
        applyFluidMode(!settings.fluidMode);
        if (fluidModeCtrl) fluidModeCtrl.updateDisplay();
      } else if (event.code === 'KeyM') {
        if (event.repeat) return;
        applyMovableBlocks(!settings.movableBlocks);
        if (movableBlocksCtrl) movableBlocksCtrl.updateDisplay();
      } else if (event.code === 'KeyV') {
        if (event.repeat) return;
        applyCameraMode(camera.mode === 'fly' ? 'orbit' : 'fly');
      } else if (event.code === 'KeyP') {
        if (event.repeat) return;
        settings.isPaused = !settings.isPaused;
        if (settings.isPaused) cancelBlockInteraction();
        else resetAutoGovernor();
        if (pauseCtrl) pauseCtrl.updateDisplay();
      } else if (event.code === 'KeyS') {
        if (event.repeat) return;
        if (settings.timeScale > 0.25) {
          savedNormalScale = settings.timeScale;
          applyTimeScale(0.15);
        } else {
          applyTimeScale(savedNormalScale > 0.25 ? savedNormalScale : 1.0);
        }
        if (timeScaleCtrl) timeScaleCtrl.updateDisplay();
      } else if (event.code === 'KeyA') {
        if (event.repeat) return;
        triggerAddParticles(1000000);
      }
      else if (event.code === 'KeyU') {
        if (event.repeat) return;
        triggerDropDuckFlock();
      }
      else if (event.code === 'KeyR') {
        if (event.repeat) return;
        resetRiverOnly();
      }
    });

    window.addEventListener('resize', () => {
      resetAutoGovernor();
      applyCanvasResolution();
    });
    document.addEventListener('visibilitychange', () => {
      resetAutoGovernor();
    });

    resetRiverOnly();
    resetCameraView();

    window.__riverBench = {
      simulator,
      renderer,
      camera,
      settings,
      get blocks() { return blocks; },
      markBlocksDirty: () => { blocksDirty = true; sceneVisualDirty = true; renderer.invalidateCull(); },
      gpuCaps,
      profile: profileState,
      profiler: gpuProfiler,
      resetProfileStats: () => { if (gpuProfiler) { gpuProfiler.resetStats(); profileState.passes = gpuProfiler.passes; } },
      setFluidMode: (on) => { applyFluidMode(on); if (fluidModeCtrl) fluidModeCtrl.updateDisplay(); },
      setRenderScale: (v) => { applyRenderScale(v); if (renderScaleCtrl) renderScaleCtrl.updateDisplay(); },
      setFastSmooth: (on) => { userTouchedFastSmooth = true; applyFastSmooth(on); if (fastSmoothCtrl) fastSmoothCtrl.updateDisplay(); },
      setMovableBlocks: (on) => { applyMovableBlocks(on); if (movableBlocksCtrl) movableBlocksCtrl.updateDisplay(); },
      setCameraMode: (mode, opts) => applyCameraMode(mode, opts),
      setFlySpeed: (v) => camera.setFlySpeed(v),
      setSlope: (deg) => { settings.slope = deg; applySlope(deg); if (slopeCtrl) slopeCtrl.updateDisplay(); },
      setTimeScale: (v) => { applyTimeScale(v); if (timeScaleCtrl) timeScaleCtrl.updateDisplay(); },
      setRadius: (r) => { applyParticleRadius(r); if (particleRadiusCtrl) particleRadiusCtrl.updateDisplay(); },
      setThickScale: (v) => { renderUniformsViews.absorption[0] = v; renderUniformsDirty = true; },
      setLighting: (i, rim, ang) => { settings.lightIntensity = i; settings.rimGlow = rim; settings.lightAngle = ang; applyLighting(); },
      spawnDucks: (n) => triggerDropDuckFlock(n || 8),
      addParticles: (n = 1000000) => triggerAddParticles(n),
      resetRiver: () => resetRiverOnly(),
      setPaused: (p) => { settings.isPaused = !!p; if (p) cancelBlockInteraction(); else resetAutoGovernor(); if (pauseCtrl) pauseCtrl.updateDisplay(); },
      setCaptureMode: (on) => { captureMode = !!on; if (captureMode) { settings.isPaused = true; cancelBlockInteraction(); } },
      stepCaptureFrame: async (dt = 1 / 60, render = true) => {
        if (simulator.motherBounce > 0) {
          simulator.motherBounce = Math.max(0, simulator.motherBounce - dt * 2.2 * settings.timeScale);
        }
        if (blocksDirty) syncBlocksToGpu();
        const enc = device.createCommandEncoder();
        if (render) {
          if (settings.fluidMode) renderUniformsViews.sim_time[0] = simulator.simTime;
          const cameraChanged = camera.dirty;
          frameCameraChanged = cameraChanged;
          if (cameraChanged || renderUniformsDirty) {
            device.queue.writeBuffer(renderUniformBuffer, 0, renderUniformsValues);
            camera.dirty = false;
            renderUniformsDirty = false;
          } else if (settings.fluidMode) {
            device.queue.writeBuffer(renderUniformBuffer, 300, renderUniformsViews.sim_time);
          }
          const sceneDirty = cameraChanged || sceneVisualDirty;
          sceneVisualDirty = false;
          renderer.prepareSceneCache(enc, sceneDirty);
        }
        simulator.execute(enc, dt, render ? prepareCullHook : null, render ? appendCullHook : null, render ? probeCamHook : null, null);
        if (render) renderer.executeRender(context, enc, simulator.numParticles, simulator.duckCount, false, null);
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        if (render) updateParticleCounter(performance.now(), true);
        return { particles: simulator.numParticles, ducks: simulator.duckCount, simTime: simulator.simTime };
      },
    };

    let frameCameraChanged = false;
    const prepareCullHook = (enc, count, willSort) => renderer.prepareCull(enc, count, willSort, frameCameraChanged);
    const probeCamHook = (pass) => renderer.appendCamWaterProbe(pass);
    const appendCullHook = (pass, count, posIdx, enc, prof) => renderer.appendCull(pass, count, posIdx, true, true, enc, prof);

    let lastTime = performance.now();
    let prevRawMs = lastTime;
    let captureMode = false;
    function frame() {
      if (captureMode) {
        requestAnimationFrame(frame);
        return;
      }
      const now = performance.now();
      const rawDtMs = now - prevRawMs;
      prevRawMs = now;
      if (settings.isPaused || document.hidden) {
        skipNextRawSample = true;
      } else if (skipNextRawSample) {
        skipNextRawSample = false;
      } else if (rawDtMs >= 1) {
        const dtSample = Math.min(rawDtMs, 200);
        autoWarmupFrames++;
        frameMsEma = frameMsEma < 0 ? dtSample : (frameMsEma * 0.92 + dtSample * 0.08);
      }
      const deltaTime = Math.min((now - lastTime) / 1000, 0.05);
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

      if (settings.fluidMode && !settings.isPaused) {
        renderUniformsViews.sim_time[0] = simulator.simTime;
      }

      const cameraChanged = camera.dirty;
      frameCameraChanged = cameraChanged;
      const hadUniformsDirty = renderUniformsDirty;
      if (cameraChanged || renderUniformsDirty) {
        device.queue.writeBuffer(renderUniformBuffer, 0, renderUniformsValues);
        camera.dirty = false;
        renderUniformsDirty = false;
      } else if (settings.fluidMode && !settings.isPaused) {
        device.queue.writeBuffer(renderUniformBuffer, 300, renderUniformsViews.sim_time);
      }

      const sceneDirty = cameraChanged || sceneVisualDirty;
      sceneVisualDirty = false;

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
        requestAnimationFrame(frame);
        return;
      }

      const profileCpuStart = profileEnabled ? performance.now() : 0;
      if (gpuProfiler) gpuProfiler.beginFrame();
      const commandEncoder = device.createCommandEncoder();
      renderer.prepareSceneCache(commandEncoder, sceneDirty);
      if (!settings.isPaused) {
        simulator.execute(commandEncoder, deltaTime, prepareCullHook, appendCullHook, probeCamHook, gpuProfiler);
      } else if (simulator.numParticles > 0 && (cameraChanged || !renderer.cullValid)) {
        renderer.executeCullStandalone(commandEncoder, simulator.numParticles, simulator.bufIdx, cameraChanged);
      }
      let queuedVisReadback = false;
      if (profileVisReadbackBuf && !profileVisPending && (now - profileLastVisCopyMs) >= 250) {
        commandEncoder.copyBufferToBuffer(renderer.bucketArgsBuffer, 0, profileVisReadbackBuf, 0, renderer.bucketArgsBuffer.size);
        profileVisPending = true;
        profileLastVisCopyMs = now;
        queuedVisReadback = true;
      }
      renderer.executeRender(context, commandEncoder, simulator.numParticles, simulator.duckCount, false, gpuProfiler);
      if (gpuProfiler) gpuProfiler.resolve(commandEncoder);
      device.queue.submit([commandEncoder.finish()]);
      if (gpuProfiler) {
        gpuProfiler.afterSubmit();
        profileState.hwGpuMs = gpuProfiler.totalMs;
        profileState.hwGpuMsEma = gpuProfiler.totalMsEma;
        profileState.passes = gpuProfiler.passes;
      }
      simulator.pollDuckStats();

      if (profileEnabled) {
        const tSubmit = performance.now();
        const cpuMs = tSubmit - profileCpuStart;
        profileState.cpuMs = cpuMs;
        profileState.cpuMsEma = profileState.cpuMsEma < 0 ? cpuMs : (profileState.cpuMsEma * 0.85 + cpuMs * 0.15);
        if (!profileGpuPending) {
          profileGpuPending = true;
          device.queue.onSubmittedWorkDone().then(() => {
            const gpuMs = performance.now() - tSubmit;
            profileGpuPending = false;
            profileState.gpuMs = gpuMs;
            profileState.gpuMsEma = profileState.gpuMsEma < 0 ? gpuMs : (profileState.gpuMsEma * 0.85 + gpuMs * 0.15);
            profileState.samples++;
          }).catch(() => {
            profileGpuPending = false;
          });
        }
        if (queuedVisReadback) {
          profileVisReadbackBuf.mapAsync(GPUMapMode.READ).then(() => {
            const arr = new Uint32Array(profileVisReadbackBuf.getMappedRange());
            let v = 0;
            for (let i = 1; i < arr.length; i += 4) v += arr[i];
            profileVisReadbackBuf.unmap();
            profileState.visCount = v;
            profileVisPending = false;
          }).catch(() => {
            profileVisPending = false;
          });
        }
      }

      updateParticleCounter(now);
      fpsFrames++;
      const fpsElapsed = now - fpsLastSampleMs;
      if (fpsElapsed >= 500) {
        const fps = Math.round((fpsFrames * 1000) / fpsElapsed);
        profileState.fps = fps;
        if (fps !== lastFpsShown) {
          if (fpsBadgeEl) fpsBadgeEl.textContent = `${fps} FPS`;
          lastFpsShown = fps;
        }
        if (settings.renderScale === 'Auto' && adaptiveEnabled && !settings.isPaused && !document.hidden && autoWarmupFrames >= 45 && frameMsEma >= 0) {
          if (frameMsEma > 26.0) {
            slowWindows++;
            fastWindows = 0;
            if (slowWindows >= 3 && autoLevel < AUTO_LEVELS.length - 1 && (now - lastAutoStepMs) >= 3000) {
              applyAutoLevel(autoLevel + 1, now);
            }
          } else if (frameMsEma < 17.5) {
            fastWindows++;
            slowWindows = 0;
            if (fastWindows >= 8 && autoLevel > 0 && (now - lastAutoStepMs) >= 3000) {
              applyAutoLevel(autoLevel - 1, now);
            }
          } else {
            slowWindows = 0;
            fastWindows = 0;
          }
        }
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
        const scaleLabel = settings.renderScale === 'Auto' ? `Auto ${AUTO_LEVELS[autoLevel].scale}x` : settings.renderScale;
        profileHudEl.textContent = `GPU ${gpuStr} · CPU ${cpuStr} · ${fpsStr} FPS · ${canvas.width}x${canvas.height} (${scaleLabel})${visStr} · ${vramTier} (${maxBufLabel} ${featTags})`;
      }
      requestAnimationFrame(frame);
    }

    requestAnimationFrame(frame);
  } catch (error) {
    if (error instanceof WebGPUUnavailableError) {
      showFallback(error.message);
      return;
    }
    console.error(error);
    document.getElementById('error-message').style.display = 'block';
    document.getElementById('error-reason').textContent = error.message || String(error);
  }
}

main();
