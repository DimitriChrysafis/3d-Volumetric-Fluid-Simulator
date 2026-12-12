function isBuggyWebKitTransient() {
    const ua = navigator.userAgent;
    if (!/AppleWebKit\//.test(ua) || /Chrome\/|Chromium\//.test(ua)) return false;
    const version = (/Version\/([\d.]+)/.exec(ua) || [])[1];
    if (!version) return true;
    const [major = 0, minor = 0] = version.split('.').map(Number);
    return major === 27 && minor >= 1;
}

export class FluidRenderer {
    constructor(
        device, canvas, presentationFormat,
        radius, fov, posvelBuffer,
        renderUniformBuffer
    ) {
        this.device = device;
        this.canvas = canvas;
        this.presentationFormat = presentationFormat;
        this.posvelBuffer = posvelBuffer;
        this.renderUniformBuffer = renderUniformBuffer;
        this.boundaryVisible = true;
        this.clearColor = { r: 0.8, g: 0.8, b: 0.8, a: 1.0 };
        this.lastParticleCount = -1;
        this.cullParamsData = new Uint32Array(4);
    }

    async initialize() {
        const [sphere, spherePrepare, wall] = await Promise.all([
            fetch('render/sphere.wgsl?v=20261212f').then(r => r.text()),
            fetch('render/spherePrepare.wgsl?v=20261212f').then(r => r.text()),
            fetch('render/wall.wgsl?v=20261212f').then(r => r.text()),
        ]);
        const sphereModule = this.device.createShaderModule({ label: 'sphere', code: sphere });
        const prepareModule = this.device.createShaderModule({ label: 'spherePrepare', code: spherePrepare });
        const wallModule = this.device.createShaderModule({ label: 'wall', code: wall });

        this.coverBuffer = this.device.createBuffer({
            label: 'occlusion cover buffer',
            size: 1024 * 1024 * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.coarseBuffer = this.device.createBuffer({
            label: 'coarse occlusion buffer',
            size: 256 * 256 * 4,
            usage: GPUBufferUsage.STORAGE,
        });
        this.visibleBuffer = this.device.createBuffer({
            label: 'visible instances buffer',
            size: this.posvelBuffer.size / 2,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX,
        });
        this.drawArgsBuffer = this.device.createBuffer({
            label: 'sphere drawIndirect buffer',
            size: 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.drawArgsBuffer, 0, new Uint32Array([4, 0, 0, 0]));

        this.cullParamsBuffer = this.device.createBuffer({
            label: 'cull params buffer',
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        this.markPipeline = this.device.createComputePipeline({
            label: 'sphere mark pipeline',
            layout: 'auto',
            compute: { module: sphereModule, entryPoint: 'mark' },
        });
        this.buildCoarsePipeline = this.device.createComputePipeline({
            label: 'sphere build_coarse pipeline',
            layout: 'auto',
            compute: { module: prepareModule, entryPoint: 'build_coarse' },
        });
        this.preparePipeline = this.device.createComputePipeline({
            label: 'sphere prepare pipeline',
            layout: 'auto',
            compute: { module: prepareModule, entryPoint: 'prepare' },
        });

        this.markBindGroup = this.device.createBindGroup({
            label: 'sphere mark bind group',
            layout: this.markPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posvelBuffer } },
                { binding: 1, resource: { buffer: this.renderUniformBuffer } },
                { binding: 2, resource: { buffer: this.cullParamsBuffer } },
                { binding: 3, resource: { buffer: this.coverBuffer } },
            ],
        });
        this.buildCoarseBindGroup = this.device.createBindGroup({
            label: 'sphere build_coarse bind group',
            layout: this.buildCoarsePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 3, resource: { buffer: this.coverBuffer } },
                { binding: 6, resource: { buffer: this.coarseBuffer } },
            ],
        });
        this.prepareBindGroup = this.device.createBindGroup({
            label: 'sphere prepare bind group',
            layout: this.preparePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posvelBuffer } },
                { binding: 1, resource: { buffer: this.renderUniformBuffer } },
                { binding: 2, resource: { buffer: this.cullParamsBuffer } },
                { binding: 3, resource: { buffer: this.coverBuffer } },
                { binding: 4, resource: { buffer: this.visibleBuffer } },
                { binding: 5, resource: { buffer: this.drawArgsBuffer } },
                { binding: 6, resource: { buffer: this.coarseBuffer } },
            ],
        });

        const sphereUniformLayout = this.device.createBindGroupLayout({
            entries: [
                {
                    binding: 1,
                    visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                    buffer: { type: 'uniform' },
                },
            ],
        });
        const spherePipelineLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [sphereUniformLayout],
        });

        this.spherePipeline = this.device.createRenderPipeline({
            label: 'sphere pipeline',
            layout: spherePipelineLayout,
            vertex: {
                module: sphereModule,
                entryPoint: 'vs',
                buffers: [
                    {
                        arrayStride: 16,
                        stepMode: 'instance',
                        attributes: [
                            { shaderLocation: 0, offset: 0, format: 'float32x3' },
                            { shaderLocation: 1, offset: 12, format: 'unorm8x4' },
                        ],
                    },
                ],
            },
            fragment: {
                module: sphereModule,
                entryPoint: 'fs',
                targets: [{ format: this.presentationFormat }],
            },
            primitive: { topology: 'triangle-strip' },
            depthStencil: {
                depthWriteEnabled: true,
                depthCompare: 'less',
                format: 'depth32float',
            },
        });

        this.wallPipeline = this.device.createRenderPipeline({
            label: 'wall pipeline',
            layout: 'auto',
            vertex: { module: wallModule },
            fragment: {
                module: wallModule,
                targets: [{ format: this.presentationFormat }],
            },
            primitive: { topology: 'triangle-list', cullMode: 'back' },
            depthStencil: {
                depthWriteEnabled: true,
                depthCompare: 'less',
                format: 'depth32float',
            },
        });

        const supportsTransient =
            typeof GPUTextureUsage !== 'undefined' &&
            'TRANSIENT_ATTACHMENT' in GPUTextureUsage &&
            !isBuggyWebKitTransient();

        this.depthTestTexture = this.device.createTexture({
            label: 'fluid depth texture',
            size: [this.canvas.width, this.canvas.height, 1],
            format: 'depth32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT |
                (supportsTransient ? GPUTextureUsage.TRANSIENT_ATTACHMENT : 0),
        });
        this.depthTestTextureView = this.depthTestTexture.createView();

        this.sphereBindGroup = this.device.createBindGroup({
            label: 'sphere bind group',
            layout: sphereUniformLayout,
            entries: [
                { binding: 1, resource: { buffer: this.renderUniformBuffer } },
            ],
        });

        this.wallBindGroup = this.device.createBindGroup({
            label: 'wall bind group',
            layout: this.wallPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuffer } },
            ],
        });

        this.colorAttachment = {
            view: null,
            clearValue: this.clearColor,
            loadOp: 'clear',
            storeOp: 'store',
        };
        this.renderPassDescriptor = {
            colorAttachments: [this.colorAttachment],
            depthStencilAttachment: {
                view: this.depthTestTextureView,
                depthClearValue: 1.0,
                depthLoadOp: 'clear',
                depthStoreOp: 'discard',
            },
        };
    }

    setBoundaryVisible(visible) {
        this.boundaryVisible = visible;
    }

    execute(context, commandEncoder, numParticles) {
        if (numParticles !== this.lastParticleCount) {
            this.cullParamsData[0] = numParticles;
            this.device.queue.writeBuffer(this.cullParamsBuffer, 0, this.cullParamsData);
            this.lastParticleCount = numParticles;
        }

        if (numParticles > 0) {
            commandEncoder.clearBuffer(this.coverBuffer);
            commandEncoder.clearBuffer(this.drawArgsBuffer, 4, 4);
            const cullPass = commandEncoder.beginComputePass();
            const groups = Math.ceil(numParticles / 128);
            cullPass.setPipeline(this.markPipeline);
            cullPass.setBindGroup(0, this.markBindGroup);
            cullPass.dispatchWorkgroups(groups);
            cullPass.setPipeline(this.buildCoarsePipeline);
            cullPass.setBindGroup(0, this.buildCoarseBindGroup);
            cullPass.dispatchWorkgroups(256);
            cullPass.setPipeline(this.preparePipeline);
            cullPass.setBindGroup(0, this.prepareBindGroup);
            cullPass.dispatchWorkgroups(groups);
            cullPass.end();
        }

        this.colorAttachment.view = context.getCurrentTexture().createView();

        const renderPassEncoder = commandEncoder.beginRenderPass(this.renderPassDescriptor);

        if (this.boundaryVisible) {
            renderPassEncoder.setBindGroup(0, this.wallBindGroup);
            renderPassEncoder.setPipeline(this.wallPipeline);
            renderPassEncoder.draw(31 * 36);
        }

        if (numParticles > 0) {
            renderPassEncoder.setBindGroup(0, this.sphereBindGroup);
            renderPassEncoder.setPipeline(this.spherePipeline);
            renderPassEncoder.setVertexBuffer(0, this.visibleBuffer);
            renderPassEncoder.drawIndirect(this.drawArgsBuffer, 0);
        }

        renderPassEncoder.end();
    }
}
