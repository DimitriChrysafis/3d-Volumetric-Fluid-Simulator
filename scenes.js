export const BOX_WIDTH = 228;
export const BOX_HEIGHT = 246;
export const BOX_DEPTH = 318;

export const MAX_BLOCKS = 8;
export const INITIAL_DUCK_CAPACITY = 256; // Dynamically doubles on GPU with no max cap!
export const BLOCK_STRIDE_FLOATS = 12; // 48 bytes
export const DUCK_STRIDE_FLOATS = 12;  // 48 bytes

// Rigid-body rotating river deck (0 deg flat to 50 deg steep chute!)
export const FLUME_CENTER_X = 114.0;
export const FLUME_HALF_W = 96.0;      // inner river width = 192 units (x in [18, 210])
export const FLUME_MID_Y = 120.0;
export const FLUME_MID_Z = 164.0;
export const FLUME_HALF_L = 138.0;     // river length along deck = 276 units (s in [-138, +138])

export const MIN_SLOPE_DEG = 0.0;
export const MAX_SLOPE_DEG = 50.0;
export const DEFAULT_SLOPE_DEG = 10.0;

export function slopeTrig(slopeDeg = DEFAULT_SLOPE_DEG) {
  const rad = Math.max(MIN_SLOPE_DEG, Math.min(MAX_SLOPE_DEG, slopeDeg)) * Math.PI / 180.0;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  return {
    rad,
    cos,
    sin,
    topY: FLUME_MID_Y + FLUME_HALF_L * sin,
    topZ: FLUME_MID_Z - FLUME_HALF_L * cos,
  };
}

export function fromFlumeLocal(x, qy, qz, trig) {
  return [
    x,
    FLUME_MID_Y + qy * trig.cos - qz * trig.sin,
    FLUME_MID_Z + qy * trig.sin + qz * trig.cos,
  ];
}

export function fromFlumeLocalInto(x, qy, qz, trig, out) {
  out[0] = x;
  out[1] = FLUME_MID_Y + qy * trig.cos - qz * trig.sin;
  out[2] = FLUME_MID_Z + qy * trig.sin + qz * trig.cos;
  return out;
}

export function toFlumeLocal(p, trig) {
  const dy = p[1] - FLUME_MID_Y;
  const dz = p[2] - FLUME_MID_Z;
  return [
    p[0] - FLUME_CENTER_X,
    dy * trig.cos + dz * trig.sin,
    -dy * trig.sin + dz * trig.cos,
  ];
}

export function clampBlockLocal(x, s, halfX = 14.4, halfZ = 4.2) {
  const minX = FLUME_CENTER_X - FLUME_HALF_W + halfX;
  const maxX = FLUME_CENTER_X + FLUME_HALF_W - halfX;
  const cx = Math.max(minX, Math.min(maxX, x));
  const cs = Math.max(-108.0 + halfZ, Math.min(120.0 - halfZ, s));
  return { x: cx, s: cs };
}

export const RIVER_CONFIG = {
  particles: 2000000,
  initialBurst: 85000,
  emitRate: 10400,
  recycleRate: 9200,
  camera: {
    distance: 445,
    target: [FLUME_CENTER_X, FLUME_MID_Y - 5, FLUME_MID_Z + 2],
    xTheta: 0.62,
    yTheta: -0.47,
  },
};

// 8 tall snap-together modular wooden planks (6 of width 32.0 = exact 192.0 river width so users can build full dams by hand!)
export function createDefaultBlocks(slopeDeg = DEFAULT_SLOPE_DEG) {
  const trig = slopeTrig(slopeDeg);
  const defs = [
    { x: 34.0,  s: -58.0, halfX: 16.0, halfZ: 4.5, height: 29.0, tone: 0 },
    { x: 66.0,  s: -58.0, halfX: 16.0, halfZ: 4.5, height: 29.0, tone: 1 },
    { x: 162.0, s:   6.0, halfX: 16.0, halfZ: 4.5, height: 29.0, tone: 1 },
    { x: 194.0, s:   6.0, halfX: 16.0, halfZ: 4.5, height: 29.0, tone: 0 },
    { x: 110.0, s:  14.0, halfX: 16.0, halfZ: 4.5, height: 29.0, tone: 2 },
    { x: 48.0,  s:  70.0, halfX: 16.0, halfZ: 4.5, height: 29.0, tone: 2 },
    { x: 118.0, s:  82.0, halfX: 16.0, halfZ: 4.5, height: 29.0, tone: 0 },
    { x: 178.0, s:  94.0, halfX: 16.0, halfZ: 4.5, height: 29.0, tone: 1 },
  ];
  return defs.map((d, i) => {
    const c = clampBlockLocal(d.x, d.s, d.halfX, d.halfZ);
    return {
      id: i,
      x: c.x,
      s: c.s,
      pos: fromFlumeLocal(c.x, 0.0, c.s, trig),
      halfX: d.halfX,
      halfZ: d.halfZ,
      height: d.height,
      vel: [0, 0, 0],
      snapped: 0,
      tone: d.tone,
    };
  });
}

// Slot 0: Giant Mother Rubber Duck perched upright on the level top plinth!
export function createMotherDuck(slopeDeg = DEFAULT_SLOPE_DEG) {
  const trig = slopeTrig(slopeDeg);
  return {
    pos: [FLUME_CENTER_X, trig.topY + 9.0, trig.topZ - 8.5],
    yaw: 0.0,
    vel: [0, 0, 0],
    angVel: 0,
    pitch: 0.04,
    roll: 0,
    scale: 15.0,
    style: 0,
  };
}

export function createRandomTopDuck(idx = 1, slopeDeg = DEFAULT_SLOPE_DEG) {
  const trig = slopeTrig(slopeDeg);
  const x = 26.0 + Math.random() * 176.0;
  const qz = -126.0 + Math.random() * 18.0;
  const pos = fromFlumeLocal(x, 11.5, qz, trig);
  const spd = 2.1 + trig.sin * 1.4 + Math.random() * 0.5;
  const styleRoll = idx % 5;
  const style = styleRoll === 3 ? 2 : (styleRoll === 4 ? 3 : (idx % 2));
  return {
    pos,
    yaw: (Math.random() - 0.5) * 0.7,
    vel: [(Math.random() - 0.5) * 0.6, -spd * trig.sin - 0.1, spd * trig.cos],
    angVel: 0,
    pitch: 0.12,
    roll: 0,
    scale: 4.6 + (idx % 3) * 0.35,
    style,
  };
}

export function createInitialDucks(babyCount = 12, slopeDeg = DEFAULT_SLOPE_DEG) {
  const trig = slopeTrig(slopeDeg);
  const ducks = [createMotherDuck(slopeDeg)];
  const spd = 2.2 + trig.sin * 1.2;
  for (let i = 0; i < babyCount; i++) {
    const laneFrac = (i + 0.5) / babyCount;
    const x = Math.max(25, Math.min(203, 26.0 + laneFrac * 176.0 + (Math.random() - 0.5) * 10.0));
    const qz = -114.0 + ((i * 39) % 210);
    const pos = fromFlumeLocal(x, 11.5, qz, trig);
    ducks.push({
      pos,
      yaw: (Math.random() - 0.5) * 0.5,
      vel: [0, -spd * trig.sin, spd * trig.cos],
      angVel: 0,
      pitch: 0.12,
      roll: 0,
      scale: 4.6 + (i % 3) * 0.35,
      style: i % 5 === 3 ? 2 : (i % 5 === 4 ? 3 : (i % 2)),
    });
  }
  return ducks;
}
