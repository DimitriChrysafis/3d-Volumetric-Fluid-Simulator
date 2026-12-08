// Timestamp readbacks run off the animation path. Never wait for a measurement
// before drawing; skip it if all staging buffers are still in use.
export class GPUFrameTimer {
    constructor(device) {
        this.device = device;
        this.enabled = device.features.has('timestamp-query');
        this.frame = 0;
        if (!this.enabled) return;
        this.querySet = device.createQuerySet({ type: 'timestamp', count: 6 });
        this.resolveBuffer = device.createBuffer({ size: 48, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        this.slots = Array.from({ length: 3 }, () => ({
            busy: false,
            buffer: device.createBuffer({ size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
        }));
    }

    beginFrame() {
        if (!this.enabled || ++this.frame % 4 !== 0) return null;
        const slot = this.slots.find(slot => !slot.busy);
        if (!slot) return null;
        slot.busy = true;
        const writes = index => ({ querySet: this.querySet, beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1 });
        return {
            compute: step => ({ timestampWrites: writes(step * 2) }),
            render: () => writes(4),
            resolve: encoder => {
                encoder.resolveQuerySet(this.querySet, 0, 6, this.resolveBuffer, 0);
                encoder.copyBufferToBuffer(this.resolveBuffer, 0, slot.buffer, 0, 48);
            },
            read: async substeps => {
                let mapped = false;
                try {
                    await slot.buffer.mapAsync(GPUMapMode.READ);
                    mapped = true;
                    const stamps = new BigUint64Array(slot.buffer.getMappedRange());
                    let computeMs = 0;
                    for (let i = 0; i < substeps; i++) computeMs += Number(stamps[i * 2 + 1] - stamps[i * 2]) / 1e6;
                    return { computeMs, renderMs: Number(stamps[5] - stamps[4]) / 1e6 };
                } finally {
                    if (mapped) slot.buffer.unmap();
                    slot.busy = false;
                }
            },
        };
    }
}
