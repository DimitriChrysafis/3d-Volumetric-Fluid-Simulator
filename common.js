export const renderUniformsValues = new ArrayBuffer(336);
export const renderUniformsViews = {
  texel_size: new Float32Array(renderUniformsValues, 0, 2),
  sphere_size: new Float32Array(renderUniformsValues, 8, 2),
  inv_projection_matrix: new Float32Array(renderUniformsValues, 16, 16),
  projection_matrix: new Float32Array(renderUniformsValues, 80, 16),
  view_matrix: new Float32Array(renderUniformsValues, 144, 16),
  inv_view_matrix: new Float32Array(renderUniformsValues, 208, 16),
  box_size: new Float32Array(renderUniformsValues, 272, 3),
  render_z_offset: new Float32Array(renderUniformsValues, 284, 1),
  box_anchor_z: new Float32Array(renderUniformsValues, 288, 1),
  scene_id: new Uint32Array(renderUniformsValues, 292, 1),
  fluid_style: new Uint32Array(renderUniformsValues, 296, 1),
  sim_time: new Float32Array(renderUniformsValues, 300, 1),
  absorption: new Float32Array(renderUniformsValues, 304, 4),
  fluid_params: new Float32Array(renderUniformsValues, 320, 4),
};

export const numParticlesMax = 16000000;
export const FIXED_POINT_MULTIPLIER = 1048576.0;
