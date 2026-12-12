struct RenderUniforms {
    texel_size: vec2f,
    sphere_size: f32,
    inv_projection_matrix: mat4x4f,
    projection_matrix: mat4x4f,
    view_matrix: mat4x4f,
    inv_view_matrix: mat4x4f,
    box_size: vec3f,
    render_z_offset: f32,
    box_anchor_z: f32,
}

struct PosVel {
    position: vec3f,
    v: vec3f,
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

@group(0) @binding(0) var<storage, read> particles: array<PosVel>;
@group(0) @binding(1) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(2) var<uniform> cull_params: CullParams;
@group(0) @binding(3) var<storage, read_write> cover: array<atomic<u32>>;

fn depth_key(dist: f32) -> u32 {
    return 0x7f800000u - bitcast<u32>(dist);
}

@compute @workgroup_size(128)
fn mark(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= cull_params.particle_count) { return; }

    let radius = uniforms.sphere_size * 0.5;
    let real_position = particles[id.x].position + vec3f(0.0, 0.0, uniforms.render_z_offset);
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

    let u = (nx * 0.5 + 0.5) * TILE_GRID_F;
    let v = (ny * 0.5 + 0.5) * TILE_GRID_F;
    let tr_x = rx * HALF_GRID_F * 0.70;
    let tr_y = ry * HALF_GRID_F * 0.70;
    if (max(tr_x, tr_y) < 0.30) { return; }

    let tx0 = max(0, i32(ceil(u - tr_x)));
    let tx1 = min(TILE_GRID - 1, i32(floor(u + tr_x)) - 1);
    let ty0 = max(0, i32(ceil(v - tr_y)));
    let ty1 = min(TILE_GRID - 1, i32(floor(v + tr_y)) - 1);
    if (tx0 > tx1 || ty0 > ty1) { return; }

    let key = depth_key(d);
    let ex1 = min(tx1, tx0 + 7);
    let ey1 = min(ty1, ty0 + 7);
    for (var ty = ty0; ty <= ey1; ty++) {
        let row = ty * TILE_GRID;
        for (var tx = tx0; tx <= ex1; tx++) {
            atomicMax(&cover[row + tx], key);
        }
    }
}

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) view_z: f32,
    @location(2) @interpolate(flat) color: vec3f,
    @location(3) @interpolate(flat) rim_scale: f32,
}

struct FragmentOutput {
    @location(0) frag_color: vec4f,
    @builtin(frag_depth) frag_depth: f32,
}

const LIGHT1_DIR = vec3f(0.57735027, 0.57735027, 0.57735027);
const LIGHT2_DIR = vec3f(-0.40824829, 0.81649658, -0.40824829);
const LIGHT3_DIR = vec3f(0.0, -0.89442719, 0.44721360);

@vertex
fn vs(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) view_position: vec3f,
    @location(1) color_rim: vec4f,
) -> VertexOutput {
    let corners = array<vec2f, 4>(
        vec2f( 0.5, -0.5),
        vec2f( 0.5,  0.5),
        vec2f(-0.5, -0.5),
        vec2f(-0.5,  0.5),
    );
    let c = corners[vertex_index];
    let corner = vec3f(c * uniforms.sphere_size, 0.0);
    let out_position = uniforms.projection_matrix * vec4f(view_position + corner, 1.0);
    return VertexOutput(out_position, c + 0.5, view_position.z, color_rim.rgb, color_rim.a * 0.3);
}

@fragment
fn fs(input: VertexOutput) -> FragmentOutput {
    let normalxy = input.uv * 2.0 - 1.0;
    let r2 = dot(normalxy, normalxy);
    if (r2 > 1.0) {
        discard;
    }
    let normalz = sqrt(1.0 - r2);
    let normal = vec3f(normalxy, normalz);

    let vz = input.view_z + normalz * (uniforms.sphere_size * 0.5);
    let frag_depth = (uniforms.projection_matrix[2][2] * vz + uniforms.projection_matrix[3][2])
                   / (uniforms.projection_matrix[2][3] * vz);

    let total_lighting = 0.4
        + max(0.0, dot(normal, LIGHT1_DIR)) * 0.8
        + max(0.0, dot(normal, LIGHT2_DIR)) * 0.4
        + max(0.0, dot(normal, LIGHT3_DIR)) * 0.3;

    let rim_base = 1.0 - normalz;
    let rim_lighting = rim_base * rim_base * input.rim_scale;

    return FragmentOutput(
        vec4f(input.color * total_lighting + vec3f(rim_lighting), 1.0),
        frag_depth,
    );
}
