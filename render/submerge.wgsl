override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;
override submerge_thr: u32 = 0x3B33u;
override submerge_center_thr: u32 = 0x3D9Au;

// Shared by the mark and prepare shaders, which bind brick_vel_f16 themselves
fn load_mass(gx: i32, gy: i32, gz: i32) -> u32 {
    let bi = ((u32(gx) >> 3u) * blocks_y + (u32(gy) >> 3u)) * blocks_z + (u32(gz) >> 3u);
    let s1 = brick_vel_f16.map[bi];
    if (s1 == 0u) { return 0u; }
    let ci = ((s1 - 1u) << 9u) | ((u32(gx) & 7u) << 6u) | ((u32(gy) & 7u) << 3u) | (u32(gz) & 7u);
    return brick_vel_f16.cells[ci].y >> 16u;
}

fn is_submerged_interior(pos_sim: vec3f) -> bool {
    let gc = vec3i(floor(pos_sim));
    if (gc.x < 1 || gc.x >= box_x - 1 || gc.y < 1 || gc.y >= box_y - 1 || gc.z < 1 || gc.z >= box_z - 1) {
        return false;
    }
    let thr = submerge_thr;
    return load_mass(gc.x, gc.y, gc.z) >= submerge_center_thr
        && load_mass(gc.x, gc.y + 1, gc.z) >= thr
        && load_mass(gc.x, gc.y, gc.z + 1) >= thr
        && load_mass(gc.x, gc.y, gc.z - 1) >= thr
        && load_mass(gc.x + 1, gc.y, gc.z) >= thr
        && load_mass(gc.x - 1, gc.y, gc.z) >= thr;
}
