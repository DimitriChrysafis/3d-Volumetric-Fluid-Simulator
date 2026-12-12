override box_x: u32 = 100u;
override box_y: u32 = 190u;
override box_z: u32 = 220u;
override blocks_y: u32 = 24u;
override blocks_z: u32 = 28u;

@group(0) @binding(0) var<storage, read_write> cells: array<vec4i>;
@group(0) @binding(1) var<storage, read_write> dirty: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> active_blocks: array<u32>;

@compute @workgroup_size(8, 8, 4)
fn clearGrid(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let packed = active_blocks[wg_id.x];
    let bx = packed >> 16u;
    let by = (packed >> 8u) & 255u;
    let bz = packed & 255u;

    if (local_id.x == 0u && local_id.y == 0u && local_id.z == 0u) {
        let block_idx = (bx * blocks_y + by) * blocks_z + bz;
        atomicStore(&dirty[block_idx], 0u);
    }

    let x = bx * 8u + local_id.x;
    let y = by * 8u + local_id.y;
    let z0 = bz * 8u + local_id.z;
    let z1 = z0 + 4u;

    if (x < box_x && y < box_y) {
        let row = (x * box_y + y) * box_z;
        if (z0 < box_z) { cells[row + z0] = vec4i(0); }
        if (z1 < box_z) { cells[row + z1] = vec4i(0); }
    }
}
