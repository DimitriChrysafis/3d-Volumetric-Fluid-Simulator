export const BOX_WIDTH = 228;
export const BOX_HEIGHT = 246;
export const BOX_DEPTH = 318;

export const MAX_BLOCKS = 8;
export const INITIAL_DUCK_CAPACITY = 256;
export const BLOCK_STRIDE_FLOATS = 12;
export const DUCK_STRIDE_FLOATS = 12;

export const FLUME_CENTER_X = 114.0;
export const FLUME_HALF_W = 96.0;
export const FLUME_MID_Y = 112.0;
export const FLUME_MID_Z = 169.0;
const FLUME_HALF_L = 138.0;

const WATERFALL_MAX_H = 76.0;
const WATERFALL_MAX_LIP_Y = 228.0;
export const WATERFALL_BACK_WALL_H = 7.6;

export function waterfallLipY(trig) {
  return Math.min(trig.topY + WATERFALL_MAX_H, WATERFALL_MAX_LIP_Y);
}

export const MIN_SLOPE_DEG = 0.0;
export const MAX_SLOPE_DEG = 50.0;
export const DEFAULT_SLOPE_DEG = 10.0;

export function slopeTrig(slopeDeg = DEFAULT_SLOPE_DEG) {
  const rad = Math.max(MIN_SLOPE_DEG, Math.min(MAX_SLOPE_DEG, slopeDeg)) * Math.PI / 180.0;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  return {
    cos,
    sin,
    topY: FLUME_MID_Y + FLUME_HALF_L * sin,
    topZ: FLUME_MID_Z - FLUME_HALF_L * cos,
  };
}

export function fromFlumeLocalInto(x, qy, qz, trig, out) {
  out[0] = x;
  out[1] = FLUME_MID_Y + qy * trig.cos - qz * trig.sin;
  out[2] = FLUME_MID_Z + qy * trig.sin + qz * trig.cos;
  return out;
}

export const RIVER_CONFIG = {
  particles: 2000000,
  initialBurst: 92000,
  emitRate: 12000,
  recycleRate: 10500,
  camera: {
    distance: 515,
    target: [FLUME_CENTER_X + 22, FLUME_MID_Y + 26, FLUME_MID_Z - 14],
    xTheta: 0.64,
    yTheta: -0.36,
  },
};

export function createDefaultBlocks(slopeDeg = DEFAULT_SLOPE_DEG) {
  const trig = slopeTrig(slopeDeg);
  const defs = [
    [34.0, -58.0, 0],
    [66.0, -58.0, 1],
    [162.0, 6.0, 1],
    [194.0, 6.0, 0],
    [110.0, 14.0, 2],
    [48.0, 70.0, 2],
    [118.0, 82.0, 0],
    [178.0, 94.0, 1],
  ];
  return defs.map(([x, s, tone]) => ({
    x,
    s,
    pos: fromFlumeLocalInto(x, 0.0, s, trig, [0, 0, 0]),
    halfX: 16.0,
    halfZ: 4.5,
    height: 29.0,
    vel: [0, 0, 0],
    snapped: 0,
    tone,
  }));
}

function duckStyle(idx) {
  const r = idx % 5;
  return r === 3 ? 2 : (r === 4 ? 3 : (idx % 2));
}

export function createRandomTopDuck(idx = 1, slopeDeg = DEFAULT_SLOPE_DEG) {
  const trig = slopeTrig(slopeDeg);
  const lipY = waterfallLipY(trig);
  const x = 26.0 + Math.random() * 176.0;
  const z = trig.topZ - 12.0 + Math.random() * 8.0;
  return {
    pos: [x, lipY + 6.5 + Math.random() * 2.0, z],
    yaw: (Math.random() - 0.5) * 0.7,
    vel: [(Math.random() - 0.5) * 0.5, -0.15, 1.35 + Math.random() * 0.45],
    angVel: 0,
    pitch: 0.14,
    roll: 0,
    scale: 4.6 + (idx % 3) * 0.35,
    style: duckStyle(idx),
  };
}

export function createInitialDucks(babyCount = 12, slopeDeg = DEFAULT_SLOPE_DEG) {
  const trig = slopeTrig(slopeDeg);
  const lipY = waterfallLipY(trig);
  // Slot 0: mother duck perched on the upper waterfall overlook
  const ducks = [{
    pos: [FLUME_CENTER_X, lipY + WATERFALL_BACK_WALL_H + 0.8 + 15.0 * 0.56, trig.topZ - 21.0],
    yaw: 0.0,
    vel: [0, 0, 0],
    angVel: 0,
    pitch: 0.06,
    roll: 0,
    scale: 15.0,
    style: 0,
  }];
  const spd = 2.2 + trig.sin * 1.2;
  for (let i = 0; i < babyCount; i++) {
    const laneFrac = (i + 0.5) / babyCount;
    const x = Math.max(25, Math.min(203, 26.0 + laneFrac * 176.0 + (Math.random() - 0.5) * 10.0));
    const top = i < 4;
    const pos = top
      ? [x, lipY + 6.5 + (i % 2) * 1.6, trig.topZ - 11.0 + i * 2.4]
      : fromFlumeLocalInto(x, 11.5, -90.0 + (((i - 4) * 42) % 190), trig, [0, 0, 0]);
    ducks.push({
      pos,
      yaw: (Math.random() - 0.5) * 0.5,
      vel: top ? [0, -0.12, 1.35] : [0, -spd * trig.sin, spd * trig.cos],
      angVel: 0,
      pitch: top ? 0.14 : 0.12,
      roll: 0,
      scale: 4.6 + (i % 3) * 0.35,
      style: duckStyle(i),
    });
  }
  return ducks;
}
