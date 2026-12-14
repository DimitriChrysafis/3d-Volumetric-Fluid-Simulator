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
    box_anchor_z: f32,
    scene_id: u32,
    fluid_style: u32,
    sim_time: f32,
    absorption: vec4f,
    fluid_params: vec4f,
}

struct CullParams {
    particle_count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

const TILE_GRID: i32 = 1024;
const TILE_GRID_F: f32 = 1024.0;
const HALF_GRID_F: f32 = 512.0;

@group(0) @binding(0) var<storage, read> particles: array<vec4f>;
@group(0) @binding(1) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(2) var<uniform> cull_params: CullParams;
@group(0) @binding(3) var<storage, read_write> cover: array<atomic<u32>>;

fn depth_key(dist: f32) -> u32 {
    return 0x7f800000u - bitcast<u32>(dist);
}

@compute @workgroup_size(128)
fn mark(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= cull_params.particle_count) { return; }

    // Camera-aware F2B traversal over B6-sorted particles
    let v02 = uniforms.view_matrix[0][2];
    let rev = select(uniforms.view_matrix[2][2] > 0.0, v02 > 0.0, abs(v02) >= 0.15);
    let pid = select(id.x, cull_params.particle_count - 1u - id.x, rev);

    let base_r = uniforms.half_size;
    let radius = select(base_r, max(0.88, base_r * 1.50), uniforms.fluid_style != 0u);
    let real_position = particles[pid].xyz + vec3f(0.0, 0.0, uniforms.render_z_offset);
    let view_pos = (uniforms.view_matrix * vec4f(real_position, 1.0)).xyz;
    let d = -view_pos.z;
    if (d <= radius + 0.2 || d >= 50000.0) { return; }

    let inv_d = 1.0 / d;
    let fx = uniforms.projection_matrix[0][0];
    let fy = uniforms.projection_matrix[1][1];
    let nx = fx * view_pos.x * inv_d;
    let ny = fy * view_pos.y * inv_d;
    let rx = abs(fx) * radius * inv_d;
    let ry = abs(fy) * radius * inv_d;

    if (nx + rx < -1.0 || nx - rx > 1.0 || ny + ry < -1.0 || ny - ry > 1.0) { return; }

    let tr_x = rx * HALF_GRID_F;
    let tr_y = ry * HALF_GRID_F;
    if (min(tr_x, tr_y) < 0.50) { return; }

    let u = (nx * 0.5 + 0.5) * TILE_GRID_F;
    let v = (ny * 0.5 + 0.5) * TILE_GRID_F;

    let cx_i = i32(floor(u));
    let cy_i = i32(floor(v));
    let tx0 = max(0, max(i32(ceil(u - tr_x)), cx_i - 4));
    let tx1 = min(TILE_GRID - 1, min(i32(floor(u + tr_x)) - 1, cx_i + 3));
    let ty0 = max(0, max(i32(ceil(v - tr_y)), cy_i - 4));
    let ty1 = min(TILE_GRID - 1, min(i32(floor(v + tr_y)) - 1, cy_i + 3));
    if (tx0 > tx1 || ty0 > ty1) { return; }

    let inv_trx = 1.0 / tr_x;
    let inv_try = 1.0 / tr_y;
    let max_key = depth_key(max(0.01, d - radius));

    let ccx = clamp(cx_i, tx0, tx1);
    let ccy = clamp(cy_i, ty0, ty1);
    if (atomicLoad(&cover[(u32(ccy) << 10u) + u32(ccx)]) >= max_key) { return; }

    for (var ty = ty0; ty <= ty1; ty++) {
        let dy_far = (abs(f32(ty) + 0.5 - v) + 0.5) * inv_try;
        let dy2 = dy_far * dy_far;
        if (dy2 >= 0.96) { continue; }
        let row = u32(ty) << 10u;
        for (var tx = tx0; tx <= tx1; tx++) {
            let dx_far = (abs(f32(tx) + 0.5 - u) + 0.5) * inv_trx;
            let r2_far = dx_far * dx_far + dy2;
            if (r2_far >= 0.96) { continue; }
            let idx = row + u32(tx);
            let cur = atomicLoad(&cover[idx]);
            if (cur < max_key) {
                let key = depth_key(max(0.01, d - radius * sqrt(1.0 - r2_far) * 0.95));
                if (cur < key) {
                    atomicMax(&cover[idx], key);
                }
            }
        }
    }
}

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) view_z: f32,
    @location(2) @interpolate(flat) color: vec3f,
    @location(3) @interpolate(flat) rim_scale: f32,
    @location(4) @interpolate(flat) l1: vec3f,
    @location(5) @interpolate(flat) l2: vec3f,
}

struct FragmentOutput {
    @location(0) frag_color: vec4f,
    @builtin(frag_depth) frag_depth: f32,
}

// Pre-scaled by directional weights (0.8, 0.4, 0.3)
const LIGHT1_SCALED = vec3f(0.46188022, 0.46188022, 0.46188022);
const LIGHT2_SCALED = vec3f(-0.16329932, 0.32659863, -0.16329932);
const LIGHT3_SCALED = vec3f(0.0, -0.26832816, 0.13416408);

@vertex
fn vs(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) view_position: vec3f,
    @location(1) color_rim: vec4f,
) -> VertexOutput {
    let corners = array<vec2f, 4>(
        vec2f( 1.0, -1.0),
        vec2f( 1.0,  1.0),
        vec2f(-1.0, -1.0),
        vec2f(-1.0,  1.0),
    );
    let c = corners[vertex_index];
    let corner = vec3f(c * uniforms.half_size, 0.0);
    let out_position = uniforms.projection_matrix * vec4f(view_position + corner, 1.0);
    let ca = uniforms.fluid_params.z;
    let sa = uniforms.fluid_params.w;
    let l1 = vec3f(LIGHT1_SCALED.x * ca - LIGHT1_SCALED.z * sa, LIGHT1_SCALED.y, LIGHT1_SCALED.x * sa + LIGHT1_SCALED.z * ca);
    let l2 = vec3f(LIGHT2_SCALED.x * ca - LIGHT2_SCALED.z * sa, LIGHT2_SCALED.y, LIGHT2_SCALED.x * sa + LIGHT2_SCALED.z * ca);
    return VertexOutput(out_position, c, view_position.z, color_rim.rgb, color_rim.a * uniforms.fluid_params.y, l1, l2);
}

@fragment
fn fs(input: VertexOutput) -> FragmentOutput {
    let normalxy = input.uv;
    let r2 = dot(normalxy, normalxy);
    if (r2 > 1.0) {
        discard;
    }
    let normalz = sqrt(1.0 - r2);
    let normal = vec3f(normalxy, normalz);

    let vz = input.view_z + normalz * uniforms.half_size;
    let frag_depth = -uniforms.projection_matrix[2][2] - uniforms.projection_matrix[3][2] / vz;

    let total_lighting = (0.4
        + max(0.0, dot(normal, input.l1))
        + max(0.0, dot(normal, input.l2))
        + max(0.0, dot(normal, LIGHT3_SCALED))) * uniforms.fluid_params.x;

    let rim_base = 1.0 - normalz;
    let rim_lighting = rim_base * rim_base * input.rim_scale;

    return FragmentOutput(
        vec4f(input.color * total_lighting + vec3f(rim_lighting), 1.0),
        frag_depth,
    );
}
