export class GpuProfiler {
    constructor(device, enabled, splitPasses = false, maxPasses = 40) {
        this.device = device;
        this.enabled = !!(enabled && device.features.has('timestamp-query'));
        this.splitPasses = this.enabled && !!splitPasses;
        this.maxQueries = maxPasses * 2;
        this.recording = false;
        this.pending = false;
        this.cursor = 0;
        this.slots = [];
        this.passes = {};
        this.totalMs = -1;
        this.totalMsEma = -1;
        this.samples = 0;

        if (this.enabled) {
            this.querySet = device.createQuerySet({
                label: 'gpu profiler timestamps',
                type: 'timestamp',
                count: this.maxQueries,
            });
            const bytes = this.maxQueries * 8;
            this.resolveBuf = device.createBuffer({
                label: 'gpu profiler resolve',
                size: bytes,
                usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
            });
            this.readbackBuf = device.createBuffer({
                label: 'gpu profiler readback',
                size: bytes,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
        }
    }

    beginFrame() {
        if (!this.enabled || this.pending) {
            this.recording = false;
            return;
        }
        this.recording = true;
        this.cursor = 0;
        this.slots.length = 0;
    }

    timestampWrites(label) {
        if (!this.recording || this.cursor + 2 > this.maxQueries) return undefined;
        const b = this.cursor;
        const e = b + 1;
        this.cursor += 2;
        this.slots.push({ label, b, e });
        return {
            querySet: this.querySet,
            beginningOfPassWriteIndex: b,
            endOfPassWriteIndex: e,
        };
    }

    beginCompute(commandEncoder, label) {
        const tw = this.timestampWrites(label);
        return tw ? commandEncoder.beginComputePass({ timestampWrites: tw }) : commandEncoder.beginComputePass();
    }

    nextCompute(commandEncoder, currentPass, label) {
        if (!this.splitPasses) return currentPass;
        currentPass.end();
        return this.beginCompute(commandEncoder, label);
    }

    withRenderTimestamps(desc, label) {
        const tw = this.timestampWrites(label);
        if (tw) desc.timestampWrites = tw;
        else if ('timestampWrites' in desc) delete desc.timestampWrites;
        return desc;
    }

    resolve(commandEncoder) {
        if (!this.recording || this.cursor === 0) {
            this.recording = false;
            return;
        }
        commandEncoder.resolveQuerySet(this.querySet, 0, this.cursor, this.resolveBuf, 0);
        commandEncoder.copyBufferToBuffer(this.resolveBuf, 0, this.readbackBuf, 0, this.cursor * 8);
    }

    afterSubmit() {
        if (!this.recording || this.cursor === 0) {
            this.recording = false;
            return;
        }
        this.recording = false;
        this.pending = true;
        const slots = this.slots.slice();
        const byteLen = this.cursor * 8;
        this.readbackBuf.mapAsync(GPUMapMode.READ, 0, byteLen).then(() => {
            const times = new BigInt64Array(this.readbackBuf.getMappedRange(0, byteLen));
            const frameSums = {};
            let total = 0;
            for (const s of slots) {
                const dtNs = Number(times[s.e] - times[s.b]);
                if (dtNs >= 0 && dtNs < 2e9) {
                    const ms = dtNs * 1e-6;
                    frameSums[s.label] = (frameSums[s.label] || 0) + ms;
                    total += ms;
                }
            }
            this.readbackBuf.unmap();
            this.pending = false;
            this.totalMs = total;
            this.totalMsEma = this.totalMsEma < 0 ? total : (this.totalMsEma * 0.85 + total * 0.15);
            for (const [k, ms] of Object.entries(frameSums)) {
                const prev = this.passes[k];
                if (!prev) {
                    this.passes[k] = { ms, ema: ms, n: 1 };
                } else {
                    prev.ms = ms;
                    prev.ema = prev.ema * 0.85 + ms * 0.15;
                    prev.n++;
                }
            }
            this.samples++;
        }).catch(() => {
            this.pending = false;
        });
    }

    resetStats() {
        this.passes = {};
        this.totalMs = -1;
        this.totalMsEma = -1;
        this.samples = 0;
    }
}
