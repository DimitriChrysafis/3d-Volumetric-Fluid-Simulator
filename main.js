import { Camera } from './camera.js?v=20261214a';
import { MLSMPMSimulator, mlsmpmParticleStructSize } from './mls-mpm/mls-mpm.js?v=20261214a';
import { FluidRenderer } from './render/fluidRender.js?v=20261214a';
import { renderUniformsValues, renderUniformsViews, numParticlesMax } from './common.js?v=20261214a';
import {
  BOX_WIDTH, BOX_HEIGHT, BOX_DEPTH,
  MAX_BLOCKS, INITIAL_DUCK_CAPACITY, BLOCK_STRIDE_FLOATS, DUCK_STRIDE_FLOATS,
  FLUME_CENTER_X, FLUME_HALF_W, FLUME_MID_Y, FLUME_MID_Z,
  MIN_SLOPE_DEG, MAX_SLOPE_DEG, DEFAULT_SLOPE_DEG,
  RIVER_CONFIG, slopeTrig, fromFlumeLocal, toFlumeLocal, clampBlockLocal,
  createDefaultBlocks, createRandomTopDuck, createInitialDucks,
} from './scenes.js?v=20261214a';

async function init() {
  const canvas = document.querySelector('canvas');
  const userAgent = navigator.userAgent.toLowerCase();
  const isZen = userAgent.includes('zen');
  const isFirefoxFamily = userAgent.includes('firefox') || isZen;

  if (!navigator.gpu) {
    if (isZen) {
      throw new Error('Zen Browser does not expose WebGPU for this demo. Use Brave/Chrome, or a Firefox build with WebGPU support enabled.');
    }
    if (isFirefoxFamily) {
      throw new Error('This Firefox-based browser is not exposing WebGPU here. Try Brave/Chrome, or a compatible Firefox build with WebGPU enabled.');
    }
    throw new Error('WebGPU is not supported on your browser.');
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('WebGPU adapter is not available in this browser session.');

  const device = await adapter.requestDevice({
    requiredLimits: {
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    }
  });
  device.addEventListener('uncapturederror', (ev) => {
    const msg = ev.error?.message || String(ev.error);
    console.error('[WebGPU]', msg);
    window.__wgpuErrors = window.__wgpuErrors || [];
    if (window.__wgpuErrors.length < 6) window.__wgpuErrors.push(msg);
  });

  const context = canvas.getContext('webgpu');
  if (!context) throw new Error('WebGPU canvas context unavailable.');

  const dpr = Math.min(window.devicePixelRatio || 2.0, 2.0);
  canvas.width = Math.max(1, Math.round(dpr * canvas.clientWidth));
  canvas.height = Math.max(1, Math.round(dpr * canvas.clientHeight));

  const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format: presentationFormat, alphaMode: 'opaque' });

  return { canvas, device, presentationFormat, context };
}

// Reusable scratch buffers for zero-GC raycasting
const _rayRo = [0, 0, 0];
const _rayRd = [0, 0, 0];
const _motherCenter = [0, 0, 0];
const _hitPos = [0, 0, 0];
const _planeOut = { x: 0, s: 0 };
const _pickOut = { idx: -1, hitMother: false };

function computeSimRayInto(rect, clientX, clientY, outRo, outRd) {
  const u = (clientX - rect.left) / rect.width;
  const v = (clientY - rect.top) / rect.height;
  const ndcX = u * 2.0 - 1.0;
  const ndcY = 1.0 - v * 2.0;

  const invP = renderUniformsViews.inv_projection_matrix;
  const invV = renderUniformsViews.inv_view_matrix;

  const cx = invP[0] * ndcX + invP[4] * ndcY + invP[12];
  const cy = invP[1] * ndcX + invP[5] * ndcY + invP[13];
  const cz = invP[2] * ndcX + invP[6] * ndcY + invP[14];
  const cw = invP[3] * ndcX + invP[7] * ndcY + invP[15];
  const vx = cx / cw, vy = cy / cw, vz = cz / cw;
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
    const { canvas, device, presentationFormat, context } = await init();
    const fpsBadgeEl = document.getElementById('fps-badge');
    let fpsFrames = 0;
    let fpsLastSampleMs = performance.now();

    const canvasElement = document.getElementById('fluidCanvas');
    let canvasRect = canvasElement.getBoundingClientRect();
    const fov = 45 * Math.PI / 180;
    const particleRadius = 0.78;
    const particleDiameter = 2 * particleRadius;
    const zoomRate = 11.0;

    renderUniformsViews.texel_size.set([1.0 / canvas.width, 1.0 / canvas.height]);
    renderUniformsViews.sphere_size.set([particleDiameter, particleRadius]);
    renderUniformsViews.fluid_params.set([1.0, 0.30, 1.0, 0.0]);

    const urlParams = new URLSearchParams(window.location.search);
    const paramParticles = parseInt(urlParams.get('particles') || '', 10);
    if (Number.isFinite(paramParticles) && paramParticles >= 50000) {
      const clamped = Math.min(numParticlesMax, paramParticles);
      const scale = clamped / RIVER_CONFIG.particles;
      RIVER_CONFIG.particles = clamped;
      RIVER_CONFIG.initialBurst = Math.min(90000, Math.round(RIVER_CONFIG.initialBurst * scale));
      RIVER_CONFIG.emitRate = Math.round(RIVER_CONFIG.emitRate * scale);
      RIVER_CONFIG.recycleRate = Math.round(RIVER_CONFIG.recycleRate * scale);
    }
    const particleCapacity = Math.min(numParticlesMax, Math.max(50000, RIVER_CONFIG.particles));

    const posBuffer = device.createBuffer({
      label: 'position + speed buffer',
      size: 16 * particleCapacity,
      usage: GPUBufferUsage.STORAGE,
    });
    const velBuffer = device.createBuffer({
      label: 'packed f16 velocity + c8 buffer',
      size: 8 * particleCapacity,
      usage: GPUBufferUsage.STORAGE,
    });
    const particleBuffer = device.createBuffer({
      label: 'packed cmat buffer',
      size: mlsmpmParticleStructSize * particleCapacity,
      usage: GPUBufferUsage.STORAGE,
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

    const simulator = new MLSMPMSimulator(
      posBuffer, velBuffer, particleBuffer, blockBuffer, duckBuffer,
      particleDiameter, device, BOX_WIDTH, BOX_HEIGHT, BOX_DEPTH, particleCapacity
    );
    await simulator.initialize();

    const renderer = new FluidRenderer(
      device, canvas, presentationFormat, particleRadius, fov,
      simulator.posBufs, renderUniformBuffer, blockBuffer, duckBuffer
    );
    await renderer.initialize();

    const paramSort = parseInt(urlParams.get('sortInterval') || '', 10);
    if (Number.isFinite(paramSort) && paramSort >= 1 && paramSort <= 4) {
      simulator.sortInterval = paramSort;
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
    let duckSpawnCounter = 12;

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
        particleCounterEl.textContent = `${p.toLocaleString()} particles · ${babyDucks} ducks`;
      }
    }

    function applySlope(newDeg) {
      slopeDeg = Math.max(MIN_SLOPE_DEG, Math.min(MAX_SLOPE_DEG, newDeg));
      flumeTrig = slopeTrig(slopeDeg);
      simulator.flumeCos = flumeTrig.cos;
      simulator.flumeSin = flumeTrig.sin;
      for (const b of blocks) {
        const wp = fromFlumeLocal(b.x, 0.0, b.s, flumeTrig);
        b.pos[0] = wp[0];
        b.pos[1] = wp[1];
        b.pos[2] = wp[2];
      }
      blocksDirty = true;
      sceneVisualDirty = true;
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
      camera.reset(canvasElement, cam.distance, target, fov, zoomRate, cam.xTheta, cam.yTheta);
    }

    // Reset River (R) preserves all wood planks right where you built them
    function resetRiverOnly() {
      duckSpawnCounter = 12;

      renderUniformsViews.box_size.set(boxSize);
      renderUniformsViews.box_anchor_z[0] = BOX_DEPTH;
      renderUniformsViews.render_z_offset[0] = -BOX_DEPTH * 0.5;
      renderUniformsViews.scene_id[0] = 7;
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
      syncBlocksToGpu();
      sceneVisualDirty = true;
      updateParticleCounter(performance.now(), true);
    }

    function resetBlocksOnly() {
      blocks = createDefaultBlocks(slopeDeg);
      hoveredIdx = -1;
      selectedIdx = -1;
      blocksDirty = true;
      sceneVisualDirty = true;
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
      for (let i = 0; i < count; i++) {
        duckSpawnCounter++;
        const duck = createRandomTopDuck(duckSpawnCounter, slopeDeg);
        const band = (i + Math.random() * 0.75) / count;
        const x = 26.0 + band * 176.0;
        const qz = -126.0 + Math.random() * 18.0;
        duck.pos = fromFlumeLocal(x, 11.5 + (i % 3) * 1.4, qz, flumeTrig);
        flock[i] = duck;
      }
      simulator.spawnDuckFlock(flock);
      updateParticleCounter(performance.now(), true);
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

      let clamped = clampBlockLocal(x, s, a.halfX, a.halfZ);
      x = clamped.x;
      s = clamped.s;

      for (let pass = 0; pass < 2; pass++) {
        for (let j = 0; j < blocks.length; j++) {
          if (j === idx) continue;
          const b = blocks[j];
          const overlapX = (a.halfX + b.halfX) - Math.abs(x - b.x);
          const overlapS = (a.halfZ + b.halfZ) - Math.abs(s - b.s);
          if (overlapX > 0.05 && overlapS > 0.05) {
            if (overlapX < overlapS) x += (x >= b.x ? overlapX : -overlapX);
            else s += (s >= b.s ? overlapS : -overlapS);
          }
        }
        clamped = clampBlockLocal(x, s, a.halfX, a.halfZ);
        x = clamped.x;
        s = clamped.s;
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

      const wp = fromFlumeLocal(x, 0.0, s, flumeTrig);
      return { x, s, pos: wp };
    }

    function pickTargetInto(clientX, clientY) {
      computeSimRayInto(canvasRect, clientX, clientY, _rayRo, _rayRd);
      _motherCenter[0] = FLUME_CENTER_X;
      _motherCenter[1] = flumeTrig.topY + 12.2;
      _motherCenter[2] = flumeTrig.topZ - 8.5;
      const tMother = raySphereIntersect(_rayRo, _rayRd, _motherCenter, 17.0);

      let bestIdx = -1;
      let bestT = tMother > 0 ? tMother : Infinity;
      for (let i = 0; i < blocks.length; i++) {
        const t = rayWoodBlockIntersect(_rayRo, _rayRd, blocks[i], flumeTrig);
        if (t > 0 && t < bestT) {
          bestT = t;
          bestIdx = i;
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
      const q = toFlumeLocal(_hitPos, flumeTrig);
      _planeOut.x = _hitPos[0];
      _planeOut.s = q[2];
      return _planeOut;
    }

    function cancelBlockInteraction() {
      pendingMove = false;
      let changed = false;
      if (selectedIdx >= 0) {
        blocks[selectedIdx].vel[0] = 0;
        blocks[selectedIdx].vel[1] = 0;
        blocks[selectedIdx].vel[2] = 0;
        for (const b of blocks) b.snapped = 0;
        selectedIdx = -1;
        changed = true;
      }
      if (hoveredIdx >= 0 || hoveringMother) {
        hoveredIdx = -1;
        hoveringMother = false;
        changed = true;
      }
      canvasElement.classList.remove('dragging-cam', 'dragging-ob', 'hover-ob');
      if (changed) {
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
          const res = snapAndPlaceBlock(selectedIdx, hit.x + dragOffsetX, hit.s + dragOffsetS);
          b.x = res.x;
          b.s = res.s;
          b.pos[0] = res.pos[0];
          b.pos[1] = res.pos[1];
          b.pos[2] = res.pos[2];
          b.vel[0] = Math.max(-2.6, Math.min(2.6, (b.pos[0] - ox) * 0.55));
          b.vel[1] = Math.max(-2.6, Math.min(2.6, (b.pos[1] - oy) * 0.55));
          b.vel[2] = Math.max(-2.6, Math.min(2.6, (b.pos[2] - oz) * 0.55));
          blocksDirty = true;
          sceneVisualDirty = true;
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

    function applyFluidMode(on) {
      const enabled = !!on;
      settings.fluidMode = enabled;
      renderer.setRenderMode(enabled ? 'fluid' : 'particles');
      renderUniformsViews.fluid_style[0] = enabled ? 1 : 0;
      renderUniformsDirty = true;
      renderer.invalidateCull();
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
      renderUniformsViews.sphere_size.set([clamped * 2.0, clamped]);
      renderUniformsDirty = true;
      renderer.invalidateCull();
    }

    function applyLighting() {
      const rad = settings.lightAngle * Math.PI / 180.0;
      renderUniformsViews.fluid_params.set([
        settings.lightIntensity,
        settings.rimGlow,
        Math.cos(rad),
        Math.sin(rad),
      ]);
      renderUniformsDirty = true;
      sceneVisualDirty = true;
    }

    const startFluidMode = urlParams.get('mode') === 'fluid';
    const settings = {
      fluidMode: startFluidMode,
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
      resetView: () => resetCameraView(),
    };
    if (startFluidMode) applyFluidMode(true);

    let pauseCtrl = null;
    if (window.dat) {
      const gui = new window.dat.GUI({ width: 235 });
      fluidModeCtrl = gui.add(settings, 'fluidMode').name('Fluid Render (F)').onChange(v => applyFluidMode(v));
      gui.add(settings, 'slope', MIN_SLOPE_DEG, MAX_SLOPE_DEG, 0.5).name('Slope (°)').onChange(v => applySlope(v));
      timeScaleCtrl = gui.add(settings, 'timeScale', 0.05, 1.0, 0.05).name('Slow Mode (S)').onChange(v => applyTimeScale(v));
      gui.add(settings, 'particleRadius', 0.30, 1.60, 0.02).name('Particle Radius').onChange(v => applyParticleRadius(v));
      gui.add(settings, 'lightIntensity', 0.30, 2.00, 0.05).name('Light Intensity').onChange(() => applyLighting());
      gui.add(settings, 'rimGlow', 0.00, 1.50, 0.05).name('Rim Glow').onChange(() => applyLighting());
      gui.add(settings, 'lightAngle', -180, 180, 5).name('Light Angle (°)').onChange(() => applyLighting());
      gui.add(settings, 'spawnDucks').name('Spawn Ducks (U)');
      gui.add(settings, 'resetRiver').name('Reset River (R)');
      gui.add(settings, 'resetBlocks').name('Reset Wood Planks');
      pauseCtrl = gui.add(settings, 'isPaused').name('Pause (P)').onChange((paused) => {
        if (paused) cancelBlockInteraction();
      });
      gui.add(settings, 'cameraMode', ['orbit', 'coolcal']).name('Camera').onChange(v => camera.setMode(v));
      gui.add(settings, 'resetView').name('Reset View');
    }

    document.addEventListener('keydown', (event) => {
      if (event.target && (event.target.tagName === 'INPUT' || event.target.tagName === 'SELECT')) return;
      if (event.code === 'KeyF') {
        if (event.repeat) return;
        applyFluidMode(!settings.fluidMode);
        if (fluidModeCtrl) fluidModeCtrl.updateDisplay();
      } else if (event.code === 'KeyP') {
        if (event.repeat) return;
        settings.isPaused = !settings.isPaused;
        if (settings.isPaused) cancelBlockInteraction();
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
      }
      else if (event.code === 'KeyU') triggerDropDuckFlock();
      else if (event.code === 'KeyR') resetRiverOnly();
    });

    window.addEventListener('resize', () => {
      canvasRect = canvasElement.getBoundingClientRect();
      const curDpr = Math.min(window.devicePixelRatio || 2.0, 2.0);
      const newW = Math.max(1, Math.round(curDpr * canvas.clientWidth));
      const newH = Math.max(1, Math.round(curDpr * canvas.clientHeight));
      if (newW !== canvas.width || newH !== canvas.height) {
        canvas.width = newW;
        canvas.height = newH;
        renderUniformsViews.texel_size.set([1.0 / newW, 1.0 / newH]);
        camera.setProjection(canvasElement, fov);
        renderUniformsDirty = true;
        sceneVisualDirty = true;
      }
    });

    resetRiverOnly();
    resetCameraView();

    window.__riverBench = {
      simulator,
      renderer,
      settings,
      blocks,
      setFluidMode: (on) => { applyFluidMode(on); if (fluidModeCtrl) fluidModeCtrl.updateDisplay(); },
      setSlope: (deg) => { settings.slope = deg; applySlope(deg); },
      setTimeScale: (v) => { applyTimeScale(v); if (timeScaleCtrl) timeScaleCtrl.updateDisplay(); },
      setRadius: (r) => applyParticleRadius(r),
      setLighting: (i, rim, ang) => { settings.lightIntensity = i; settings.rimGlow = rim; settings.lightAngle = ang; applyLighting(); },
      spawnDucks: (n) => triggerDropDuckFlock(n || 8),
      resetRiver: () => resetRiverOnly(),
      setPaused: (p) => { settings.isPaused = !!p; if (p) cancelBlockInteraction(); if (pauseCtrl) pauseCtrl.updateDisplay(); },
    };

    const prepareCullHook = (enc, count) => renderer.prepareCull(enc, count);
    const appendCullHook = (pass, count, posIdx) => renderer.appendCull(pass, count, posIdx);

    let lastTime = performance.now();
    function frame() {
      const now = performance.now();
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

      if (blocksDirty) syncBlocksToGpu();

      if (settings.fluidMode && !settings.isPaused) {
        renderUniformsViews.sim_time[0] = simulator.simTime;
        renderUniformsDirty = true;
      }

      const cameraChanged = camera.dirty;
      if (cameraChanged || renderUniformsDirty) {
        device.queue.writeBuffer(renderUniformBuffer, 0, renderUniformsValues);
        camera.dirty = false;
        renderUniformsDirty = false;
      }

      const sceneDirty = cameraChanged || sceneVisualDirty;
      sceneVisualDirty = false;

      const commandEncoder = device.createCommandEncoder();
      if (!settings.isPaused) {
        simulator.execute(commandEncoder, deltaTime, prepareCullHook, appendCullHook);
      } else if (simulator.numParticles > 0 && (cameraChanged || !renderer.cullValid)) {
        renderer.executeCullStandalone(commandEncoder, simulator.numParticles, simulator.bufIdx);
      }
      renderer.executeRender(context, commandEncoder, simulator.numParticles, simulator.duckCount, sceneDirty);
      device.queue.submit([commandEncoder.finish()]);
      simulator.pollDuckStats();

      updateParticleCounter(now);
      fpsFrames++;
      const fpsElapsed = now - fpsLastSampleMs;
      if (fpsElapsed >= 500) {
        const fps = Math.round((fpsFrames * 1000) / fpsElapsed);
        if (fpsBadgeEl) fpsBadgeEl.textContent = `${fps} FPS`;
        fpsFrames = 0;
        fpsLastSampleMs = now;
      }
      requestAnimationFrame(frame);
    }

    requestAnimationFrame(frame);
  } catch (error) {
    console.error(error);
    document.getElementById('error-message').style.display = 'block';
    document.getElementById('error-reason').textContent = error.message || String(error);
  }
}

main();
