// Split 40B particle emitter (16B pos + 8B pack2x16float vel_c8 + 16B c_mats) + strided steady-state recycler
struct EmitParams {
    old_count: u32,
    new_count: u32,
    slice_stride: u32,
    frame_seed: u32,
    max_recycle: u32,
    flume_cos: f32,
    flume_sin: f32,
    _p2: u32,
}

const FLUME_CX: f32 = 114.0;
const FLUME_MID_Y: f32 = 120.0;
const FLUME_MID_Z: f32 = 164.0;

@group(0) @binding(0) var<storage, read_write> pos_buf: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> vel_buf: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> c_mats: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> recycle_counter: array<atomic<u32>, 1>;
@group(0) @binding(4) var<uniform> params: EmitParams;

var<workgroup> wg_done: u32;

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
    let qz = -132.0 + r.z * 16.0;
    let qy = 1.6 + r.y * 9.4;
    let c = params.flume_cos;
    let s = params.flume_sin;
    let wy = FLUME_MID_Y + qy * c - qz * s;
    let wz = FLUME_MID_Z + qy * s + qz * c;

    let c_prof = 1.0 - 0.14 * abs(r.x * 2.0 - 1.0);
    let spd = (1.75 + s * 2.1) * c_prof;
    let vy = -spd * s - 0.08;
    let vz = spd * c;
    let v_len = sqrt(vy * vy + vz * vz);
    pos_buf[idx] = vec4f(x, wy, wz, v_len);
    vel_buf[idx] = vec2<u32>(pack2x16float(vec2f(0.0, vy)), pack2x16float(vec2f(vz, 0.0)));
    c_mats[idx] = vec4<u32>(0u);
}

@compute @workgroup_size(128)
fn emit(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (lid.x == 0u) {
        let cap_hit = (params.max_recycle == 0u) || (atomicLoad(&recycle_counter[0]) >= params.max_recycle);
        wg_done = select(0u, 1u, cap_hit);
    }
    workgroupBarrier();

    let stride = params.slice_stride;
    if (stride > 1u) {
        if (wg_done != 0u) { return; }
        let phase = params.frame_seed & (stride - 1u);
        let p = id.x * stride + phase;
        if (p >= params.old_count) { return; }

        let pos = pos_buf[p].xyz;
        let qz = -(pos.y - FLUME_MID_Y) * params.flume_sin + (pos.z - FLUME_MID_Z) * params.flume_cos;
        if (qz > 132.0 || pos.y < 4.0) {
            let slot = atomicAdd(&recycle_counter[0], 1u);
            if (slot < params.max_recycle) {
                let seed = (p * 1973u) ^ (params.frame_seed * 9277u) ^ 0x517cc1b7u;
                writeRiverParticle(p, rand3(seed));
            }
        }
        return;
    }

    if (id.x >= params.new_count) { return; }
    let seed = (id.x * 1973u) ^ (params.frame_seed * 9277u) ^ 26699u;
    if (id.x >= params.old_count) {
        writeRiverParticle(id.x, rand3(seed));
        return;
    }

    if (wg_done != 0u) { return; }

    let pos = pos_buf[id.x].xyz;
    let qz = -(pos.y - FLUME_MID_Y) * params.flume_sin + (pos.z - FLUME_MID_Z) * params.flume_cos;
    let stray = pos.y < 4.0;
    if (qz > 132.0 || stray) {
        let gate = select(pcg(seed ^ 0x9e3779b9u) & 7u, 0u, stray);
        if (gate == 0u) {
            let slot = atomicAdd(&recycle_counter[0], 1u);
            if (slot < params.max_recycle) {
                writeRiverParticle(id.x, rand3(seed ^ 0x517cc1b7u));
            }
        }
    }
}
