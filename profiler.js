export class GpuProfiler {
    constructor(device, enabled, splitPasses = false, maxPasses = 40, onSample = null) {
        this.device = device;
        this.enabled = !!(enabled && device?.features?.has('timestamp-query'));
        this.splitPasses = this.enabled && !!splitPasses;
        this.maxPasses = maxPasses;
        this.maxQueries = maxPasses * 2;
        this.onSample = onSample;
        this.recording = false;
        this.pending = false;
        this.pendingCount = 0;
        this.epoch = 0;
        this.cursor = 0;
        this.passes = {};
        this.totalMs = -1;
        this.totalMsEma = -1;
        this.samples = 0;
        this.querySet = null;
        this.resolveBuf = null;
        this.ring = [];
        this.ringIndex = 0;
        this.activeSlot = null;
        this.twDescs = null;
        this.computePassDescs = null;
        this._frameSums = null;
        this._applyPass = null;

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
            for (let i = 0; i < 3; i++) {
                const slot = {
                    buf: device.createBuffer({
                        label: `gpu profiler readback ${i}`,
                        size: bytes,
                        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
                    }),
                    pending: false,
                    cursor: 0,
                    epoch: 0,
                    labels: new Array(maxPasses),
                    onMapped: null,
                    onError: null,
                };
                slot.onMapped = () => this._onSlotMapped(slot);
                slot.onError = () => this._onSlotError(slot);
                this.ring.push(slot);
            }
            this.twDescs = new Array(maxPasses);
            this.computePassDescs = new Array(maxPasses);
            for (let i = 0; i < maxPasses; i++) {
                const tw = {
                    querySet: this.querySet,
                    beginningOfPassWriteIndex: i * 2,
                    endOfPassWriteIndex: i * 2 + 1,
                };
                this.twDescs[i] = tw;
                this.computePassDescs[i] = { timestampWrites: tw };
            }
            this._frameSums = new Map();
            this._applyPass = (ms, k) => {
                const prev = this.passes[k];
                if (!prev) {
                    this.passes[k] = { ms, ema: ms, n: 1 };
                } else {
                    prev.ms = ms;
                    prev.ema = prev.ema * 0.85 + ms * 0.15;
                    prev.n++;
                }
            };
        }
    }

    setSplitPasses(split) {
        this.splitPasses = this.enabled && !!split;
    }

    beginFrame() {
        if (!this.enabled) {
            this.recording = false;
            this.activeSlot = null;
            return;
        }
        let slot = null;
        for (let i = 0; i < this.ring.length; i++) {
            const idx = (this.ringIndex + i) % this.ring.length;
            const candidate = this.ring[idx];
            if (!candidate.pending && candidate.buf.mapState === 'unmapped') {
                slot = candidate;
                this.ringIndex = (idx + 1) % this.ring.length;
                break;
            }
        }
        if (!slot) {
            this.recording = false;
            this.activeSlot = null;
            return;
        }
        this.activeSlot = slot;
        this.recording = true;
        this.cursor = 0;
        slot.cursor = 0;
    }

    timestampWrites(label) {
        if (!this.recording || this.cursor + 2 > this.maxQueries) return undefined;
        const idx = this.cursor >> 1;
        this.cursor += 2;
        this.activeSlot.labels[idx] = label;
        return this.twDescs[idx];
    }

    beginCompute(commandEncoder, label) {
        if (!this.recording || this.cursor + 2 > this.maxQueries) {
            return commandEncoder.beginComputePass();
        }
        const idx = this.cursor >> 1;
        this.cursor += 2;
        this.activeSlot.labels[idx] = label;
        return commandEncoder.beginComputePass(this.computePassDescs[idx]);
    }

    nextCompute(commandEncoder, currentPass, label) {
        if (!this.splitPasses || !this.recording || this.cursor + 2 > this.maxQueries) return currentPass;
        currentPass.end();
        return this.beginCompute(commandEncoder, label);
    }

    withRenderTimestamps(desc, label) {
        desc.timestampWrites = this.timestampWrites(label);
        return desc;
    }

    resolve(commandEncoder) {
        if (!this.recording || this.cursor === 0 || !this.activeSlot) {
            this.recording = false;
            this.activeSlot = null;
            return;
        }
        this.activeSlot.cursor = this.cursor;
        commandEncoder.resolveQuerySet(this.querySet, 0, this.cursor, this.resolveBuf, 0);
        commandEncoder.copyBufferToBuffer(this.resolveBuf, 0, this.activeSlot.buf, 0, this.cursor * 8);
    }

    afterSubmit() {
        const slot = this.activeSlot;
        this.activeSlot = null;
        if (!this.recording || !slot || slot.cursor === 0) {
            this.recording = false;
            return;
        }
        this.recording = false;
        slot.pending = true;
        slot.epoch = this.epoch;
        this.pendingCount++;
        this.pending = true;
        slot.buf.mapAsync(GPUMapMode.READ, 0, slot.cursor * 8).then(slot.onMapped, slot.onError);
    }

    _onSlotMapped(slot) {
        let updated = false;
        try {
            if (this.enabled && slot.epoch === this.epoch) {
                const passCount = slot.cursor >> 1;
                const times = new BigUint64Array(slot.buf.getMappedRange(0, slot.cursor * 8));
                const frameSums = this._frameSums;
                frameSums.clear();
                let total = 0;
                let validSlots = 0;
                for (let i = 0; i < passCount; i++) {
                    const b = times[i * 2];
                    const e = times[i * 2 + 1];
                    if (e >= b) {
                        const dtNs = Number(e - b);
                        if (dtNs < 2e9) {
                            const ms = dtNs * 1e-6;
                            const label = slot.labels[i];
                            const prev = frameSums.get(label);
                            frameSums.set(label, prev === undefined ? ms : prev + ms);
                            total += ms;
                            validSlots++;
                        }
                    }
                }
                if (validSlots > 0) {
                    this.totalMs = total;
                    this.totalMsEma = this.totalMsEma < 0 ? total : (this.totalMsEma * 0.85 + total * 0.15);
                    frameSums.forEach(this._applyPass);
                    this.samples++;
                    updated = true;
                }
            }
        } catch {
        } finally {
            slot.buf.unmap();
            if (slot.pending) {
                slot.pending = false;
                this.pendingCount--;
                this.pending = this.pendingCount > 0;
            }
        }
        if (updated && this.onSample) this.onSample(this);
    }

    _onSlotError(slot) {
        if (slot.pending) {
            slot.pending = false;
            this.pendingCount--;
            this.pending = this.pendingCount > 0;
        }
    }

    resetStats() {
        this.epoch++;
        this.passes = {};
        this.totalMs = -1;
        this.totalMsEma = -1;
        this.samples = 0;
    }

    destroy() {
        this.enabled = false;
        this.splitPasses = false;
        this.recording = false;
        this.activeSlot = null;
        this.epoch++;
        this.querySet?.destroy();
        this.resolveBuf?.destroy();
        this.querySet = null;
        this.resolveBuf = null;
        for (let i = 0; i < this.ring.length; i++) {
            this.ring[i].buf.destroy();
            this.ring[i].pending = false;
        }
        this.ring.length = 0;
        this.pendingCount = 0;
        this.pending = false;
    }
}
