// Sparse 8x8x8 brick-pool clearer:
// - Streams contiguous 512-cell bricks directly by pool slot (wg_id.x)
// - Clears brick_mass.map + brick_vel_f16.map entries and zeroes brick_mass.cells
// - brick_vel.cells is zeroed inline during updateGrid

struct BrickVelMap {
    map: array<u32, 35964>,
}

struct BrickMass {
    map: array<i32, 35964>,
    bricks: array<u32, 24576>,
    hdr: array<u32, 4>,
    cells: array<i32>,
}

override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;

@group(0) @binding(1) var<storage, read_write> brick_mass: BrickMass;
@group(0) @binding(2) var<storage, read_write> next_indirect: array<u32, 3>;
@group(0) @binding(3) var<storage, read_write> brick_vel_f16: BrickVelMap;
@group(0) @binding(4) var<storage, read> prev_indirect: array<u32, 3>;

@compute @workgroup_size(64)
fn clearMap(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.x;
    if (gid == 0u) {
        brick_mass.hdr[0] = 0u;
        brick_mass.hdr[1] = 0u;
        next_indirect[0] = 0u;
    }
    let n = prev_indirect[0];
    for (var slot = gid; slot < n; slot += 4096u) {
        let packed = brick_mass.bricks[slot];
        let bx = packed >> 16u;
        let by = (packed >> 8u) & 255u;
        let bz = packed & 255u;
        let block_idx = (bx * blocks_y + by) * blocks_z + bz;
        brick_mass.map[block_idx] = 0;
        brick_vel_f16.map[block_idx] = 0u;
    }
}
