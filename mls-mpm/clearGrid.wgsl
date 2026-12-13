override box_x: u32 = 192u;
override box_y: u32 = 112u;
override box_z: u32 = 340u;
override blocks_y: u32 = 14u;
override blocks_z: u32 = 43u;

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

    // Coalesced mapping: warp-contiguous local_id.x -> contiguous z axis!
    let z = bz * 8u + local_id.x;
    let y = by * 8u + local_id.y;
    let x0 = bx * 8u + local_id.z;
    let x1 = x0 + 4u;

    if (y < box_y && z < box_z) {
        let yz = y * box_z + z;
        let stride_x = box_y * box_z;
        if (x0 < box_x) { cells[x0 * stride_x + yz] = vec4i(0); }
        if (x1 < box_x) { cells[x1 * stride_x + yz] = vec4i(0); }
    }
}
