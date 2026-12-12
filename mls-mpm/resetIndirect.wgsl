@group(0) @binding(0) var<storage, read_write> indirect_args: array<atomic<u32>, 3>;

@compute @workgroup_size(1)
fn resetIndirect() {
    atomicStore(&indirect_args[0], 0u);
}
