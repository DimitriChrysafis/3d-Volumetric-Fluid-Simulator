import { mat4 } from 'https://unpkg.com/wgpu-matrix@3.4.0/dist/3.x/wgpu-matrix.module.js';
import { renderUniformsValues, renderUniformsViews as u } from './common.js?v=20261216b';
import { BOX_WIDTH, BOX_HEIGHT, BOX_DEPTH } from './scenes.js?v=20261216b';

const path = [
  [-218, 340, 390, 126, 216,  59, -1],
  [-146, 317, 357, 118, 213,  65, -2],
  [ -65, 286, 323, 103, 221,  81, -4],
  [   3, 259, 272, 110, 199,  89, -2],
  [ 119, 195, 224, 129, 171, 109,  6],
  [ 196, 163, 218, 108, 158, 132,  5],
  [ 177, 155, 260, 108, 147, 158, -2],
  [  82, 134, 273, 117, 125, 189, -6],
  [  35, 165, 254, 122, 156, 166, -5],
  [  52, 217, 258, 115, 165, 153,  4],
  [  77, 252, 324, 124, 206, 153,  5],
  [ 160, 268, 341, 111, 211, 151,  2],
  [ 237, 291, 335, 110, 222, 152, -3],
  [ 276, 314, 329, 117, 240, 156, -3],
  [ 322, 357, 324, 128, 255, 157, -1],
];

function pose(t) {
  const phase = Math.min(10, t / 1.4);
  const i = Math.min(9, Math.floor(phase));
  const points = path.slice(i, i + 6);
  for (let n = 5; n > 0; n--) {
    for (let j = 0; j < n; j++) {
      const w = (phase - i + n - j - 1) / n;
      points[j] = points[j].map((v, k) => v + w * (points[j + 1][k] - v));
    }
  }
  return points[0];
}

function frameCamera(t, canvas, fov) {
  const [x, y, z, tx, ty, tz, bank] = pose(t);
  const view = mat4.lookAt([x, y, z], [tx, ty, tz], [0, 1, 0]);
  mat4.multiply(mat4.rotationZ(bank * Math.PI / 180), view, u.view_matrix);
  mat4.inverse(u.view_matrix, u.inv_view_matrix);
  const fy = (0.865 + 0.053 * Math.cos(Math.PI * t / 14)) / Math.tan(fov / 2);
  u.projection_matrix.set([fy * canvas.height / canvas.width, 0, 0, 0, 0, fy, 0, 0, 0, 0, 0, -1, 0, 0, 0.5, 0]);
  mat4.inverse(u.projection_matrix, u.inv_projection_matrix);
  u.texel_size.set([1 / canvas.width, 1 / canvas.height]);
  u.sim_time[0] = t;
}

export async function startAlpine({ simulator: sim, renderer, canvas, context, blockBuffer, renderUniformBuffer, fov, urlParams }) {
  const { device } = sim;
  document.getElementById('particle-counter').hidden = true;
  renderer.setRenderMode('fluid');
  u.fluid_style[0] = 1;
  u.scene_id[0] = 8;
  u.box_size.set([BOX_WIDTH, BOX_HEIGHT, BOX_DEPTH]);
  u.box_anchor_z[0] = BOX_DEPTH;
  u.sphere_size.set([0.57, 0.39]);
  u.absorption[0] = 1;
  const blocks = new Float32Array([0, 0, 0, 0.5, 1, 0, 174, 0]);
  new Int32Array(blocks.buffer, 4, 2).fill(-1);
  const seed = await device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code: await (await fetch('mls-mpm/reservoir.wgsl')).text() }), entryPoint: 'fill' },
  });
  const bind = device.createBindGroup({
    layout: seed.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: sim.posBufs[0] } }],
  });

  function reset() {
    sim.timeScale = 0.5;
    sim.resetRiver({ particles: sim.particleCapacity, initialBurst: 0, emitRate: 0, recycleRate: 0 }, u.box_size);
    sim.numParticles = sim.particleCapacity;
    renderer.invalidateBins();
    renderer.invalidateCull();
    const enc = device.createCommandEncoder();
    enc.clearBuffer(sim.velCmatBuffer);
    const pass = enc.beginComputePass();
    pass.setPipeline(seed);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(625, 100);
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  const prepare = (enc, count, sort) => renderer.prepareCull(enc, count, sort, true);
  const cull = (pass, count, index, enc) => renderer.appendCull(pass, count, index, false, true, enc);

  async function stepCaptureFrame(dt = 1 / 60, render = true) {
    const t = (sim.frameCounter + 1) / 60;
    const a = Math.min(1, Math.max(0, (t - 1.12) / 1.99));
    blocks[6] = 174 - 103 * a * a * (3 - 2 * a);
    device.queue.writeBuffer(blockBuffer, 0, blocks);
    const enc = device.createCommandEncoder();
    if (render) {
      frameCamera(t, canvas, fov);
      device.queue.writeBuffer(renderUniformBuffer, 0, renderUniformsValues);
      renderer.prepareSceneCache(enc, true);
    }
    sim.execute(enc, dt, render ? prepare : null, render ? cull : null);
    if (render) renderer.executeRender(context, enc, sim.numParticles, 0, false);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    return { particles: sim.numParticles, simTime: t };
  }

  let capture = urlParams.get('capture') === '1';
  async function frame() {
    if (!capture) {
      if (sim.frameCounter >= 840) reset();
      await stepCaptureFrame();
    }
    requestAnimationFrame(frame);
  }
  reset();
  window.__riverBench = { simulator: sim, renderer, stepCaptureFrame, resetRiver: reset, setCaptureMode: on => { capture = on; } };
  requestAnimationFrame(frame);
}
