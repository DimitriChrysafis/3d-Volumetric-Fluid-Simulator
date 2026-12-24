// Shared structs, appended to every render shader
struct RenderUniforms {
    texel_size: vec2f,
    sphere_size: f32,
    half_size: f32,
    inv_projection_matrix: mat4x4f,
    projection_matrix: mat4x4f,
    view_matrix: mat4x4f,
    inv_view_matrix: mat4x4f,
    box_size: vec3f,
    render_z_offset: f32,
    fluid_style: u32,
    sim_time: f32,
    thick_scale: f32,
    fluid_params: vec4f, // [lightIntensity, rimGlow, cosLightAng, sinLightAng]
}

struct HiZParams {
    w: u32,
    h: u32,
    pad_w: u32,
    pad_h: u32,
    coarse_w: u32,
    coarse_h: u32,
    super_w: u32,
    super_h: u32,
    mega_w: u32,
    mega_h: u32,
    off_coarse: u32,
    off_super: u32,
    off_mega: u32,
    gen_base: u32,
    off_fmin2: u32,
    fmin2_w: u32,
}

struct BrickVelF16 {
    map: array<u32, 35964>,
    cells: array<vec2<u32>>,
}
