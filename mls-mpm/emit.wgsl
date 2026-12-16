// Split particle emitter (8B 18/18/19/9 packed pos or 16B vec4f pos + 16B unified vel+C vec4<u32>) + block-strided steady-state recycler
struct EmitParams {
    old_count: u32,
    new_count: u32,
    slice_stride: u32,
    frame_seed: u32,
    max_recycle: u32,
    flume_cos: f32,
    flume_sin: f32,
    emit_mode: u32,
}

const FLUME_CX: f32 = 114.0;
const FLUME_MID_Y: f32 = 112.0;
const FLUME_MID_Z: f32 = 169.0;

/*POS_DECL*/@group(0) @binding(0) var<storage, read_write> pos_buf: array<vec2<u32>>;/*END_POS_DECL*/
@group(0) @binding(1) var<storage, read_write> vel_cmat_buf: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> recycle_counter: array<atomic<u32>, 1>;
@group(0) @binding(4) var<uniform> params: EmitParams;

var<workgroup> wg_done: u32;

/*POS_PACK_FNS*//*END_POS_PACK_FNS*/

/*POS_FNS*/
fn loadPos(p: u32) -> vec3f { return unpackPos(pos_buf[p]); }
fn storeEmitPos(idx: u32, pos: vec3f, v_len: f32) {
    pos_buf[idx] = packQ(quantizePos(pos, idx, params.frame_seed ^ 0x51a7c3d1u), encodeSpeed9(v_len));
}
/*END_POS_FNS*/

fn pcg(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand3(seed: u32) -> vec3f {
    let h0 = pcg(seed);
    let h1 = pcg(h0);
    let h2 = pcg(h1);
    return vec3f(f32(h0), f32(h1), f32(h2)) * (1.0 / 4294967296.0);
}

fn writeRiverParticle(idx: u32, r: vec3f) {
    let x = 20.5 + r.x * 187.0;
    let c = params.flume_cos;
    let s = params.flume_sin;
    let top_y = FLUME_MID_Y + 138.0 * s;
    let top_z = FLUME_MID_Z - 138.0 * c;
    let lip_y = min(top_y + 76.0, 228.0);
    let wy = min(lip_y + 1.1 + r.y * 8.2, 241.0);
    let wz = max(5.0, top_z - 14.5 + r.z * 14.8);

    let c_prof = 1.0 - 0.12 * abs(r.x * 2.0 - 1.0);
    let vz = (1.18 + s * 0.35) * c_prof;
    let vy = -0.06;
    let v_len = sqrt(vy * vy + vz * vz);
    storeEmitPos(idx, vec3f(x, wy, wz), v_len);
    vel_cmat_buf[idx] = vec4<u32>(pack2x16float(vec2f(0.0, vy)), pack2x16float(vec2f(vz, 0.0)), 0u, 0u);
}

fn writeCannonParticle(idx: u32, r: vec3f) {
    let x = 36.0 + r.x * 156.0;
    let qz = -90.0 + r.z * 78.0;
    let c = params.flume_cos;
    let s = params.flume_sin;
    let qy_cap = min(62.0, max(24.0, (124.0 + qz * s) / max(c, 0.5)));
    let qy_lo = max(12.0, qy_cap - 24.0);
    let qy = qy_lo + r.y * (qy_cap - qy_lo);
    let wy = FLUME_MID_Y + qy * c - qz * s;
    let wz = FLUME_MID_Z + qy * s + qz * c;
    let vx = (r.x - 0.5) * 0.45;
    let v_qy = -2.20;
    let v_qz = 3.40;
    let vy = v_qy * c - v_qz * s;
    let vz = v_qy * s + v_qz * c;
    let v_len = sqrt(vx * vx + vy * vy + vz * vz);
    storeEmitPos(idx, vec3f(x, wy, wz), v_len);
    vel_cmat_buf[idx] = vec4<u32>(pack2x16float(vec2f(vx, vy)), pack2x16float(vec2f(vz, 0.0)), 0u, 0u);
}

@compute @workgroup_size(128)
fn emit(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let wg_lin = wg.x + wg.y * 32768u;
    let stride = params.slice_stride;
    if (stride > 1u) {
        if (params.max_recycle == 0u) { return; }
        let phase = params.frame_seed & (stride - 1u);
        let p = ((wg_lin * stride + phase) << 7u) | lid.x;
        if (p < params.old_count) {
            let pos = loadPos(p);
            let dy = pos.y - FLUME_MID_Y;
            let dz = pos.z - FLUME_MID_Z;
            let qy = dy * params.flume_cos + dz * params.flume_sin;
            let qz = -dy * params.flume_sin + dz * params.flume_cos;
            if (qz > 132.0 || pos.y < 4.0 || pos.x < 16.0 || pos.x > 212.0 || (qy < -1.5 && qz > -136.0)) {
                if (atomicLoad(&recycle_counter[0]) < params.max_recycle) {
                    let slot = atomicAdd(&recycle_counter[0], 1u);
                    if (slot < params.max_recycle) {
                        let seed = (p * 1973u) ^ (params.frame_seed * 9277u) ^ 0x517cc1b7u;
                        writeRiverParticle(p, rand3(seed));
                    }
                }
            }
        }
        return;
    } else {
        if (lid.x == 0u) {
            let cap_hit = (params.max_recycle == 0u) || (atomicLoad(&recycle_counter[0]) >= params.max_recycle);
            wg_done = select(0u, 1u, cap_hit);
        }
        workgroupBarrier();

        let pid = (wg_lin << 7u) | lid.x;
        if (pid >= params.new_count) { return; }
        let seed = (pid * 1973u) ^ (params.frame_seed * 9277u) ^ 26699u;
        if (pid >= params.old_count) {
            if (params.emit_mode == 1u) {
                writeCannonParticle(pid, rand3(seed));
            } else {
                writeRiverParticle(pid, rand3(seed));
            }
            return;
        }

        if (wg_done != 0u) { return; }

        let pos = loadPos(pid);
        let dy = pos.y - FLUME_MID_Y;
        let dz = pos.z - FLUME_MID_Z;
        let qy = dy * params.flume_cos + dz * params.flume_sin;
        let qz = -dy * params.flume_sin + dz * params.flume_cos;
        let stray = pos.y < 4.0;
        if (qz > 132.0 || stray || pos.x < 16.0 || pos.x > 212.0 || (qy < -1.5 && qz > -136.0)) {
            let gate = select(pcg(seed ^ 0x9e3779b9u) & 7u, 0u, stray);
            if (gate == 0u) {
                let slot = atomicAdd(&recycle_counter[0], 1u);
                if (slot < params.max_recycle) {
                    writeRiverParticle(pid, rand3(seed ^ 0x517cc1b7u));
                }
            }
        }
    }
}
