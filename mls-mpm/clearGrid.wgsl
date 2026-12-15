// Sparse 8x8x8 brick-pool clearer:
// - Streams contiguous 512-cell bricks directly by pool slot (wg_id.x)
// - Clears brick_mass.map + brick_vel.map entries and skips vel writes on zero-mass cells

struct CellVel {
    vx: i32,
    vy: i32,
    vz: i32,
}

struct BrickVel {
    map: array<u32, 35964>,
    cells: array<CellVel>,
}

struct BrickVelMap {
    map: array<u32, 35964>,
}

struct BrickMass {
    map: array<i32, 35964>,
    bricks: array<u32, 10240>,
    hdr: array<u32, 4>,
    cells: array<i32>,
}

override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;

@group(0) @binding(0) var<storage, read_write> brick_vel: BrickVel;
@group(0) @binding(1) var<storage, read_write> brick_mass: BrickMass;
@group(0) @binding(2) var<storage, read_write> next_indirect: array<u32, 3>;
@group(0) @binding(3) var<storage, read_write> brick_vel_f16: BrickVelMap;

@compute @workgroup_size(8, 4, 8)
fn clearGrid(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let slot = wg_id.x;
    if (local_id.x == 0u && local_id.y == 0u && local_id.z == 0u) {
        let packed = brick_mass.bricks[slot];
        let bx = packed >> 16u;
        let by = (packed >> 8u) & 255u;
        let bz = packed & 255u;
        let block_idx = (bx * blocks_y + by) * blocks_z + bz;
        brick_mass.map[block_idx] = 0;
        brick_vel.map[block_idx] = 0u;
        brick_vel_f16.map[block_idx] = 0u;
        if (slot == 0u) {
            brick_mass.hdr[0] = 0u;
            next_indirect[0] = 0u;
        }
    }

    let base = slot << 9u;
    let loc0 = (local_id.z << 6u) | (local_id.y << 3u) | local_id.x;
    let zero_v = CellVel(0, 0, 0);

    let i0 = base | loc0;
    if (brick_mass.cells[i0] != 0) {
        brick_mass.cells[i0] = 0;
        brick_vel.cells[i0] = zero_v;
    }
    let i1 = i0 + 32u;
    if (brick_mass.cells[i1] != 0) {
        brick_mass.cells[i1] = 0;
        brick_vel.cells[i1] = zero_v;
    }
}
