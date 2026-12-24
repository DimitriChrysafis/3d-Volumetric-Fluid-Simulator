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
  if (!shaders.has(path)) shaders.set(path, fetchShader(path));
  return shaders.get(path);
}

async function fetchShader(path) {
  for (let left = 3; ; left--) {
    try {
      const r = await fetch(`${path}.wgsl?v=20261222a`);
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
