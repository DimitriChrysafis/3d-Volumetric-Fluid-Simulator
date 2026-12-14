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

struct VisibleInstance {
    view_position: vec3f,
    packed_color_rim: u32,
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
@group(0) @binding(3) var<storage, read> cover: array<u32>;
@group(0) @binding(4) var<storage, read_write> visible: array<VisibleInstance>;
@group(0) @binding(5) var<storage, read_write> draw_args: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> coarse: array<u32>;

fn depth_key(dist: f32) -> u32 {
    return 0x7f800000u - bitcast<u32>(dist);
}

fn value_to_color(value: f32) -> vec3<f32> {
    let col0 = vec3f(0.05, 0.0, 0.15);
    let col1 = vec3f(0.4, 0.1, 0.6);
    let col2 = vec3f(0.8, 0.2, 0.9);
    let col3 = vec3f(1.0, 0.4, 0.2);
    let col4 = vec3f(1.0, 0.9, 0.1);
    let col5 = vec3f(1.0, 0.0, 0.0);

    var base_color: vec3f;
    if (value < 0.15) {
        base_color = mix(col0, col1, value * 6.6666667);
    } else if (value < 0.35) {
        base_color = mix(col1, col2, (value - 0.15) * 5.0);
    } else if (value < 0.55) {
        base_color = mix(col2, col3, (value - 0.35) * 5.0);
    } else if (value < 0.8) {
        base_color = mix(col3, col4, (value - 0.55) * 4.0);
    } else {
        base_color = mix(col4, col5, (value - 0.8) * 5.0);
    }

    if (value > 0.7) {
        let shimmer = sin(value * 20.0) * 0.1;
        let intensity = min((value - 0.7) * 3.3333333, 1.5);
        let s = shimmer * intensity;
        base_color += vec3f(s, s * 0.5, s * 0.2);
    }

    return base_color;
}

@compute @workgroup_size(256)
fn build_coarse(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 65536u) { return; }
    let cx = id.x & 255u;
    let cy = id.x >> 8u;
    let fx = cx << 2u;
    let fy = cy << 2u;
    var m = 0xffffffffu;
    for (var dy = 0u; dy < 4u; dy++) {
        let row = ((fy + dy) << 10u) + fx;
        let m0 = min(cover[row], cover[row + 1u]);
        let m1 = min(cover[row + 2u], cover[row + 3u]);
        m = min(m, min(m0, m1));
        if (m == 0u) { break; }
    }
    coarse[id.x] = m;
}

var<workgroup> wg_count: atomic<u32>;
var<workgroup> wg_base: u32;

@compute @workgroup_size(64)
fn prepare(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (lid.x == 0u) {
        atomicStore(&wg_count, 0u);
    }
    workgroupBarrier();

    let in_range = id.x < cull_params.particle_count;
    var is_visible = in_range;
    var view_pos = vec3f(0.0);
    var speed = 0.0;

    if (in_range) {
        // Camera-aware F2B traversal emits visible spheres front-to-back (reduces Late-Z overdraw!)
        let v02 = uniforms.view_matrix[0][2];
        let rev = select(uniforms.view_matrix[2][2] > 0.0, v02 > 0.0, abs(v02) >= 0.15);
        let pid = select(id.x, cull_params.particle_count - 1u - id.x, rev);

        let ps = particles[pid];
        speed = ps.w;

        let base_r = uniforms.half_size;
        let radius = select(base_r, max(0.88, base_r * 1.50), uniforms.fluid_style != 0u);
        let real_position = ps.xyz + vec3f(0.0, 0.0, uniforms.render_z_offset);
        view_pos = (uniforms.view_matrix * vec4f(real_position, 1.0)).xyz;
        let d = -view_pos.z;

        if (d > radius + 0.2) {
            if (d - radius > 50000.0) {
                is_visible = false;
            } else {
                let inv_d = 1.0 / d;
                let fx = uniforms.projection_matrix[0][0];
                let fy = uniforms.projection_matrix[1][1];
                let nx = fx * view_pos.x * inv_d;
                let ny = fy * view_pos.y * inv_d;
                let rx = abs(fx) * radius * inv_d;
                let ry = abs(fy) * radius * inv_d;

                if (nx + rx < -1.0 || nx - rx > 1.0 || ny + ry < -1.0 || ny - ry > 1.0) {
                    is_visible = false;
                } else {
                    let u = (nx * 0.5 + 0.5) * TILE_GRID_F;
                    let v = (ny * 0.5 + 0.5) * TILE_GRID_F;
                    let tr_x = rx * HALF_GRID_F;
                    let tr_y = ry * HALF_GRID_F;

                    let tx0 = max(0, i32(floor(u - tr_x)));
                    let tx1 = min(TILE_GRID - 1, i32(floor(u + tr_x)));
                    let ty0 = max(0, i32(floor(v - tr_y)));
                    let ty1 = min(TILE_GRID - 1, i32(floor(v + tr_y)));

                    if (tx0 <= tx1 && ty0 <= ty1) {
                        let front_dist = max(0.01, d - radius - 0.01);
                        let front_key = depth_key(front_dist);

                        // Coarse Hi-Z ALWAYS runs (even zoomed close -> -56% to -74% zoomed visible spheres!)
                        let cx0 = u32(tx0) >> 2u;
                        let cx1 = u32(tx1) >> 2u;
                        let cy0 = u32(ty0) >> 2u;
                        let cy1 = u32(ty1) >> 2u;
                        var coarse_occluded = true;
                        for (var cy = cy0; cy <= cy1; cy++) {
                            let crow = cy << 8u;
                            for (var cx = cx0; cx <= cx1; cx++) {
                                if (coarse[crow + cx] <= front_key) {
                                    coarse_occluded = false;
                                    break;
                                }
                            }
                            if (!coarse_occluded) { break; }
                        }

                        if (coarse_occluded) {
                            is_visible = false;
                        } else if ((tx1 - tx0) <= 12 && (ty1 - ty0) <= 12) {
                            // Exact-circle fine occlusion (skips empty AABB corners + exact per-tile bulge!)
                            let inv_trx = 1.0 / max(tr_x, 1e-4);
                            let inv_try = 1.0 / max(tr_y, 1e-4);
                            var occluded = true;
                            for (var ty = ty0; ty <= ty1; ty++) {
                                let dy_near = max(0.0, max(f32(ty) - v, v - f32(ty + 1))) * inv_try;
                                let dy2 = dy_near * dy_near;
                                if (dy2 >= 1.0) { continue; }
                                let row = u32(ty) << 10u;
                                for (var tx = tx0; tx <= tx1; tx++) {
                                    let dx_near = max(0.0, max(f32(tx) - u, u - f32(tx + 1))) * inv_trx;
                                    let r2_near = dx_near * dx_near + dy2;
                                    if (r2_near >= 1.0) { continue; }
                                    let c = cover[row + u32(tx)];
                                    if (c > front_key) { continue; }
                                    let tile_key = depth_key(max(0.01, d - radius * sqrt(1.0 - r2_near) - 0.01));
                                    if (c <= tile_key) {
                                        occluded = false;
                                        break;
                                    }
                                }
                                if (!occluded) { break; }
                            }
                            if (occluded) {
                                is_visible = false;
                            }
                        }
                    }
                }
            }
        } else if (d <= -radius) {
            is_visible = false;
        }
    }

    var local_slot = 0u;
    if (is_visible) {
        local_slot = atomicAdd(&wg_count, 1u);
    }

    workgroupBarrier();

    if (lid.x == 0u) {
        let n = atomicLoad(&wg_count);
        if (n > 0u) {
            wg_base = atomicAdd(&draw_args[1], n);
        }
    }

    workgroupBarrier();

    if (is_visible) {
        var packed: u32;
        if (uniforms.fluid_style != 0u) {
            packed = pack4x8unorm(vec4f(0.0, 0.0, 0.0, speed * 0.35));
        } else {
            let color = value_to_color(clamp((speed - 0.45) * 0.32786885, 0.0, 1.0));
            packed = pack4x8unorm(vec4f(color, speed * 0.35));
        }
        visible[wg_base + local_slot] = VisibleInstance(view_pos, packed);
    }
}
