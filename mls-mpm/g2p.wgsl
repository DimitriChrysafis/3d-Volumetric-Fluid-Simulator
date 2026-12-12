struct PosVel {
    position: vec3f,
    v: vec3f,
}
struct CMat {
    c0: f32, c1: f32, c2: f32,
    c3: f32, c4: f32, c5: f32,
    c6: f32, c7: f32, c8: f32,
}
struct SimUniforms {
    real_box_size: vec3f,
    _pad0: u32,
    wall_velocity_z: f32,
    boundary_width: f32,
    particle_count: u32,
    _pad1: u32,
}

override fixed_point_multiplier: f32 = 1e7;
override dt: f32 = 0.20;
override box_y: i32 = 190;
override box_z: i32 = 220;

@group(0) @binding(0) var<storage, read_write> posvel: array<PosVel>;
@group(0) @binding(1) var<storage, read_write> c_mats: array<CMat>;
@group(0) @binding(2) var<storage, read> cells: array<vec4i>;
@group(0) @binding(3) var<uniform> sim_state: SimUniforms;

@compute @workgroup_size(128)
fn g2p(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= sim_state.particle_count) { return; }

    let orig_pos = posvel[id.x].position;
    let cell_idx = floor(orig_pos);
    let d = orig_pos - (cell_idx + 0.5);
    let w0 = 0.5 * (0.5 - d) * (0.5 - d);
    let w1 = 0.75 - d * d;
    let w2 = 0.5 * (0.5 + d) * (0.5 + d);

    let stride_y = box_z;
    let stride_x = box_y * box_z;
    let base = (i32(cell_idx.x) - 1) * stride_x + (i32(cell_idx.y) - 1) * stride_y + (i32(cell_idx.z) - 1);

    let wx0 = w0.x; let wx1 = w1.x; let wx2 = w2.x;
    let wy0 = w0.y; let wy1 = w1.y; let wy2 = w2.y;
    let wz0 = w0.z; let wz1 = w1.z; let wz2 = w2.z;
    let dx0 = -1.0 - d.x; let dx1 = -d.x; let dx2 = 1.0 - d.x;
    let dy0 = -1.0 - d.y; let dy1 = -d.y; let dy2 = 1.0 - d.y;
    let dz0 = -1.0 - d.z; let dz1 = -d.z; let dz2 = 1.0 - d.z;

    var raw_v = vec3f(0.0);
    var b0 = vec3f(0.0);
    var b1 = vec3f(0.0);
    var b2 = vec3f(0.0);

    // gx = 0
    {
        let wxy0 = wx0 * wy0;
        let c00 = cells[base]; let v00 = vec3f(f32(c00.x), f32(c00.y), f32(c00.z)) * (wxy0 * wz0);
        let c01 = cells[base + 1]; let v01 = vec3f(f32(c01.x), f32(c01.y), f32(c01.z)) * (wxy0 * wz1);
        let c02 = cells[base + 2]; let v02 = vec3f(f32(c02.x), f32(c02.y), f32(c02.z)) * (wxy0 * wz2);
        let vxy0 = v00 + v01 + v02;
        raw_v += vxy0; b0 += vxy0 * dx0; b1 += vxy0 * dy0; b2 += v00 * dz0 + v01 * dz1 + v02 * dz2;

        let r1 = base + stride_y; let wxy1 = wx0 * wy1;
        let c10 = cells[r1]; let v10 = vec3f(f32(c10.x), f32(c10.y), f32(c10.z)) * (wxy1 * wz0);
        let c11 = cells[r1 + 1]; let v11 = vec3f(f32(c11.x), f32(c11.y), f32(c11.z)) * (wxy1 * wz1);
        let c12 = cells[r1 + 2]; let v12 = vec3f(f32(c12.x), f32(c12.y), f32(c12.z)) * (wxy1 * wz2);
        let vxy1 = v10 + v11 + v12;
        raw_v += vxy1; b0 += vxy1 * dx0; b1 += vxy1 * dy1; b2 += v10 * dz0 + v11 * dz1 + v12 * dz2;

        let r2 = base + 2 * stride_y; let wxy2 = wx0 * wy2;
        let c20 = cells[r2]; let v20 = vec3f(f32(c20.x), f32(c20.y), f32(c20.z)) * (wxy2 * wz0);
        let c21 = cells[r2 + 1]; let v21 = vec3f(f32(c21.x), f32(c21.y), f32(c21.z)) * (wxy2 * wz1);
        let c22 = cells[r2 + 2]; let v22 = vec3f(f32(c22.x), f32(c22.y), f32(c22.z)) * (wxy2 * wz2);
        let vxy2 = v20 + v21 + v22;
        raw_v += vxy2; b0 += vxy2 * dx0; b1 += vxy2 * dy2; b2 += v20 * dz0 + v21 * dz1 + v22 * dz2;
    }

    // gx = 1
    {
        let bx = base + stride_x;
        let wxy0 = wx1 * wy0;
        let c00 = cells[bx]; let v00 = vec3f(f32(c00.x), f32(c00.y), f32(c00.z)) * (wxy0 * wz0);
        let c01 = cells[bx + 1]; let v01 = vec3f(f32(c01.x), f32(c01.y), f32(c01.z)) * (wxy0 * wz1);
        let c02 = cells[bx + 2]; let v02 = vec3f(f32(c02.x), f32(c02.y), f32(c02.z)) * (wxy0 * wz2);
        let vxy0 = v00 + v01 + v02;
        raw_v += vxy0; b0 += vxy0 * dx1; b1 += vxy0 * dy0; b2 += v00 * dz0 + v01 * dz1 + v02 * dz2;

        let r1 = bx + stride_y; let wxy1 = wx1 * wy1;
        let c10 = cells[r1]; let v10 = vec3f(f32(c10.x), f32(c10.y), f32(c10.z)) * (wxy1 * wz0);
        let c11 = cells[r1 + 1]; let v11 = vec3f(f32(c11.x), f32(c11.y), f32(c11.z)) * (wxy1 * wz1);
        let c12 = cells[r1 + 2]; let v12 = vec3f(f32(c12.x), f32(c12.y), f32(c12.z)) * (wxy1 * wz2);
        let vxy1 = v10 + v11 + v12;
        raw_v += vxy1; b0 += vxy1 * dx1; b1 += vxy1 * dy1; b2 += v10 * dz0 + v11 * dz1 + v12 * dz2;

        let r2 = bx + 2 * stride_y; let wxy2 = wx1 * wy2;
        let c20 = cells[r2]; let v20 = vec3f(f32(c20.x), f32(c20.y), f32(c20.z)) * (wxy2 * wz0);
        let c21 = cells[r2 + 1]; let v21 = vec3f(f32(c21.x), f32(c21.y), f32(c21.z)) * (wxy2 * wz1);
        let c22 = cells[r2 + 2]; let v22 = vec3f(f32(c22.x), f32(c22.y), f32(c22.z)) * (wxy2 * wz2);
        let vxy2 = v20 + v21 + v22;
        raw_v += vxy2; b0 += vxy2 * dx1; b1 += vxy2 * dy2; b2 += v20 * dz0 + v21 * dz1 + v22 * dz2;
    }

    // gx = 2
    {
        let bx = base + 2 * stride_x;
        let wxy0 = wx2 * wy0;
        let c00 = cells[bx]; let v00 = vec3f(f32(c00.x), f32(c00.y), f32(c00.z)) * (wxy0 * wz0);
        let c01 = cells[bx + 1]; let v01 = vec3f(f32(c01.x), f32(c01.y), f32(c01.z)) * (wxy0 * wz1);
        let c02 = cells[bx + 2]; let v02 = vec3f(f32(c02.x), f32(c02.y), f32(c02.z)) * (wxy0 * wz2);
        let vxy0 = v00 + v01 + v02;
        raw_v += vxy0; b0 += vxy0 * dx2; b1 += vxy0 * dy0; b2 += v00 * dz0 + v01 * dz1 + v02 * dz2;

        let r1 = bx + stride_y; let wxy1 = wx2 * wy1;
        let c10 = cells[r1]; let v10 = vec3f(f32(c10.x), f32(c10.y), f32(c10.z)) * (wxy1 * wz0);
        let c11 = cells[r1 + 1]; let v11 = vec3f(f32(c11.x), f32(c11.y), f32(c11.z)) * (wxy1 * wz1);
        let c12 = cells[r1 + 2]; let v12 = vec3f(f32(c12.x), f32(c12.y), f32(c12.z)) * (wxy1 * wz2);
        let vxy1 = v10 + v11 + v12;
        raw_v += vxy1; b0 += vxy1 * dx2; b1 += vxy1 * dy1; b2 += v10 * dz0 + v11 * dz1 + v12 * dz2;

        let r2 = bx + 2 * stride_y; let wxy2 = wx2 * wy2;
        let c20 = cells[r2]; let v20 = vec3f(f32(c20.x), f32(c20.y), f32(c20.z)) * (wxy2 * wz0);
        let c21 = cells[r2 + 1]; let v21 = vec3f(f32(c21.x), f32(c21.y), f32(c21.z)) * (wxy2 * wz1);
        let c22 = cells[r2 + 2]; let v22 = vec3f(f32(c22.x), f32(c22.y), f32(c22.z)) * (wxy2 * wz2);
        let vxy2 = v20 + v21 + v22;
        raw_v += vxy2; b0 += vxy2 * dx2; b1 += vxy2 * dy2; b2 += v20 * dz0 + v21 * dz1 + v22 * dz2;
    }

    let inv_fp = 1.0 / fixed_point_multiplier;
    var velocity = raw_v * inv_fp;
    let c_scale = 4.0 * inv_fp;
    let col0 = b0 * c_scale;
    let col1 = b1 * c_scale;
    let col2 = b2 * c_scale;

    let real_box_size = sim_state.real_box_size;
    var position = orig_pos + velocity * dt;
    position = clamp(position, vec3f(1.0), real_box_size - 2.0);

    let k = 3.0;
    let wall_stiffness = 0.3;
    let x_n = position + velocity * dt * k;
    let wall_min = vec3f(3.0);
    let wall_max = real_box_size - 4.0;
    if (x_n.x < wall_min.x) { velocity.x += wall_stiffness * (wall_min.x - x_n.x); }
    if (x_n.x > wall_max.x) { velocity.x += wall_stiffness * (wall_max.x - x_n.x); }
    if (x_n.y < wall_min.y) { velocity.y += wall_stiffness * (wall_min.y - x_n.y); }
    if (x_n.y > wall_max.y) { velocity.y += wall_stiffness * (wall_max.y - x_n.y); }
    if (x_n.z < wall_min.z) { velocity.z += wall_stiffness * (wall_min.z - x_n.z); }
    if (x_n.z > wall_max.z) {
        if (sim_state.wall_velocity_z < 0.0) {
            velocity.z = min(velocity.z, sim_state.wall_velocity_z);
        }
        velocity.z += wall_stiffness * (wall_max.z - x_n.z);
    }

    posvel[id.x].position = position;
    posvel[id.x].v = velocity;
    c_mats[id.x] = CMat(
        col0.x, col0.y, col0.z,
        col1.x, col1.y, col1.z,
        col2.x, col2.y, col2.z,
    );
}
