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

struct CullParams {
    particle_count: u32,
    vis_ctrl: u32,
}

struct SmoothParams {
    w: u32,
    h: u32,
    tiles_x: u32,
    tiles_y: u32,
    speed_row_words: u32,
}

const FULLSCREEN_VERTS = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0),
);

const BASE_LIGHT_A = vec3f( 0.6202, 0.6202,  0.4802);
const BASE_LIGHT_B = vec3f(-0.6514, 0.4209, -0.6313);

fn rotLightY(v: vec3f, ca: f32, sa: f32) -> vec3f {
    return vec3f(v.x * ca - v.z * sa, v.y, v.x * sa + v.z * ca);
}

fn fluidSplatRadius(half_size: f32, sphere_size: f32) -> f32 {
    return select(max(0.45, half_size * 1.50), sphere_size, sphere_size > 0.0);
}

fn splatRadius(half_size: f32, sphere_size: f32, is_fluid: bool) -> f32 {
    return select(half_size, fluidSplatRadius(half_size, sphere_size), is_fluid);
}
