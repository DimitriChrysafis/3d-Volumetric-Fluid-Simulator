export const renderUniformsValues = new ArrayBuffer(320);
export const renderUniformsViews = {
  texel_size: new Float32Array(renderUniformsValues, 0, 2),
  sphere_size: new Float32Array(renderUniformsValues, 8, 2),
  inv_projection_matrix: new Float32Array(renderUniformsValues, 16, 16),
  projection_matrix: new Float32Array(renderUniformsValues, 80, 16),
  view_matrix: new Float32Array(renderUniformsValues, 144, 16),
  inv_view_matrix: new Float32Array(renderUniformsValues, 208, 16),
  box_size: new Float32Array(renderUniformsValues, 272, 3),
  render_z_offset: new Float32Array(renderUniformsValues, 284, 1),
  fluid_style: new Uint32Array(renderUniformsValues, 288, 1),
  sim_time: new Float32Array(renderUniformsValues, 292, 1),
  thick_scale: new Float32Array(renderUniformsValues, 296, 1),
  fluid_params: new Float32Array(renderUniformsValues, 304, 4),
};

export const numParticlesMax = 16000000;
export const FIXED_POINT_MULTIPLIER = 1048576.0;

const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);
export function f32ToF16Bits(x) {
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

// Each file is fetched once, with retries for dropped connections
const shaders = new Map();
export function loadShader(path) {
  if (!shaders.has(path)) {
    const p = fetchShader(path);
    shaders.set(path, p);
    p.catch(() => { if (shaders.get(path) === p) shaders.delete(path); });
  }
  return shaders.get(path);
}

async function fetchShader(path) {
  const pref = globalThis.__wgsl?.get(path);
  if (pref) {
    globalThis.__wgsl.delete(path);
    if (!globalThis.__wgsl.size) delete globalThis.__wgsl;
    const text = await pref;
    if (text !== null) return text;
  }
  for (let left = 3; ; left--) {
    try {
      const r = await fetch(`${path}.wgsl?v=20261226a`);
      if (!r.ok) throw new Error(`Could not load ${path}.wgsl (${r.status})`);
      return await r.text();
    } catch (e) {
      if (left === 0) throw e;
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
  }
}

// Shader sources mark their swappable parts as /*NAME*/ ... /*END_NAME*/
export const blockRe = (name) => new RegExp(`/\\*${name}\\*/[\\s\\S]*?/\\*END_${name}\\*/`, 'g');

// Compiles the first variant the device accepts. They run from fastest to most portable; the last one has no fallback.
export async function compileFirst(device, variants) {
  for (const [label, compile] of variants.slice(0, -1)) {
    device.pushErrorScope('validation');
    const compiled = compile(label);
    const scope = device.popErrorScope();
    try {
      const [pipelines, err] = await Promise.all([compiled, scope]);
      if (!err) return pipelines;
      console.warn(`${label} fallback:`, err.message);
    } catch (e) {
      console.warn(`${label} fallback:`, e);
    }
  }
  const [label, compile] = variants.at(-1);
  return compile(label);
}

export function isCameraMoving(c) {
  const k = c.keys, v = c.velocity;
  return c.dirty || k.forward || k.backward || k.left || k.right || k.up || k.down
    || (c.mode === 'fly' && (v[0] !== 0 || v[1] !== 0 || v[2] !== 0));
}

export function createAutoGovernor({ count, slowNeed = 2, downMs = 20.5, upMs = 17.5, panicMs = 42, panicNeed = 6, stepMs = 2500, holdMin = 8, holdMax = 128, findNext }) {
  let level = 0, ema = -1, warmMs = 0, slow = 0, fast = 0, panic = 0, skip = true;
  let hold = holdMin, lastStep = -Infinity, lastPromo = -Infinity, floor = 0;
  let idleMs = -1, idleAt = 0;
  const nextOf = (cur, dir) => findNext ? findNext(cur, dir) : (cur + dir >= 0 && cur + dir < count ? cur + dir : -1);
  const underBudget = (now) => idleMs > 0 && (now - idleAt) < 1500 && idleMs < 18;
  const reset = (full = false) => {
    ema = -1; warmMs = 0; slow = fast = panic = 0; skip = true; idleMs = -1; idleAt = 0;
    if (full) { hold = holdMin; lastPromo = -Infinity; floor = 0; }
  };
  const stepTo = (next, now) => {
    const prev = level;
    level = Math.max(0, Math.min(count - 1, next));
    if (level > prev) {
      if (now - lastPromo <= 15000) { hold = Math.min(holdMax, hold * 2); floor = Math.max(floor, level); }
      lastPromo = -Infinity;
    } else if (level < prev) {
      lastPromo = now;
    }
    lastStep = now;
    reset(false);
    return level;
  };
  return {
    get level() { return level; },
    setLevel(n) { level = Math.max(0, Math.min(count - 1, n)); reset(true); },
    skipNext() { skip = true; },
    reset,
    noteIdle(ms, now) { if (ms > 0 && ms < 2000) { idleMs = ms; idleAt = now; } },
    frame(rawDt, now, active) {
      if (!active) { skip = true; return -1; }
      if (skip) { skip = false; return -1; }
      if (rawDt < 1) return -1;
      const d = Math.min(rawDt, 200);
      warmMs += d;
      ema = ema < 0 ? d : ema + (d - ema) * (1 - Math.exp(-d / 350));
      panic = d > panicMs ? panic + 1 : 0;
      if (warmMs >= 1000 && panic >= panicNeed && (now - lastStep) >= 1200 && !underBudget(now)) {
        const next = nextOf(level, 1);
        panic = 0;
        if (next >= 0) return stepTo(next, now);
      }
      return -1;
    },
    window(now, active) {
      if (!active || warmMs < 1000 || ema < 0) return -1;
      if (ema > downMs && !underBudget(now)) {
        slow++; fast = Math.max(0, fast - 2);
        if (slow >= slowNeed && (now - lastStep) >= stepMs) {
          const next = nextOf(level, 1);
          if (next >= 0) return stepTo(next, now);
        }
      } else if (ema < upMs) {
        fast++; slow = 0;
        if (fast >= hold && level > floor && (now - lastStep) >= stepMs) {
          const prev = nextOf(level, -1);
          if (prev >= floor) return stepTo(prev, now);
        }
      } else {
        slow = 0; fast = Math.max(0, fast - 1);
      }
      return -1;
    },
  };
}
