import { Camera } from './camera.js?v=20261109f'
import { MLSMPMSimulator, mlsmpmParticleStructSize } from './mls-mpm/mls-mpm.js?v=20261109f'
import { FluidRenderer } from './render/fluidRender.js?v=20261109f'
import { renderUniformsValues, renderUniformsViews, numParticlesMax } from './common.js?v=20261109f'
import { SimulationClock, PistonMotion, getRenderSize } from './simulationTiming.js?v=20261109f'
import { FramePacer, FrameBudget } from './framePacing.js?v=20261109f'
import { GPUFrameTimer } from './optimization/gpuTimer.js?v=20261109f'

const BOX_WIDTH = 100;
const BOX_HEIGHT = 190;
const BASE_BOX_DEPTH = 100;
const MAX_BOX_DEPTH = 220;
const SCENE_PULLBACK_RATIO = 0.5;

const DEFAULT_BOX_LENGTH = 220;
const DEFAULT_MIN_LENGTH = 120;
const DEFAULT_PERIOD_SECONDS = 8.0;
const DEFAULT_FLUID_LENGTH = 100;
const DEFAULT_PISTON_POWER = 0.7;
const DEFAULT_PUSH_WIDTH = 3.0;
const DEFAULT_PARTICLE_COUNT = 400000;
const DEFAULT_CAMERA_DISTANCE = 350;
const SIMULATION_HINT = 'Space: drop a bunny · P: pause / resume';

async function init() {
  const canvas = document.querySelector('canvas');
  const userAgent = navigator.userAgent.toLowerCase();
  const isZen = userAgent.includes('zen');
  const isFirefoxFamily = userAgent.includes('firefox') || isZen;

  if (!navigator.gpu) {
    if (isZen) {
      throw new Error('Zen Browser does not expose WebGPU for this demo. Use Brave/Chrome, or a Firefox build with WebGPU support enabled.');
    }
    if (isFirefoxFamily) {
      throw new Error('This Firefox-based browser is not exposing WebGPU here. Try Brave/Chrome, or a compatible Firefox build with WebGPU enabled.');
    }
    throw new Error('WebGPU is not supported on your browser.');
  }

  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    throw new Error('WebGPU adapter is not available in this browser session.');
  }

  const device = await adapter.requestDevice({
    requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [],
    requiredLimits: {
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    }
  });
  const context = canvas.getContext('webgpu');

  if (!context) {
    throw new Error();
  }

  [canvas.width, canvas.height] = getRenderSize(canvas.clientWidth, canvas.clientHeight,
    window.devicePixelRatio, device.limits.maxTextureDimension2D);

  const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format: presentationFormat });

  return { canvas, device, presentationFormat, context };
}

async function main() {
  while (!window.dat || !window.Stats) {
    await new Promise(resolve => setTimeout(resolve, 100));
  }

  try {
    const { canvas, device, presentationFormat, context } = await init();
    const canvasElement = document.getElementById('fluidCanvas');
    const fov = 45 * Math.PI / 180;
    const radius = 0.75;
    const diameter = 2 * radius;
    const zoomRate = 10.0;

    renderUniformsViews.texel_size.set([1.0 / canvas.width, 1.0 / canvas.height]);
    renderUniformsViews.sphere_size.set([radius, radius]);

    const particleBuffer = device.createBuffer({
      label: 'particles buffer',
      size: mlsmpmParticleStructSize * numParticlesMax,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    const posvelBuffer = device.createBuffer({
      label: 'position buffer',
      size: 32 * numParticlesMax,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    const renderUniformBuffer = device.createBuffer({
      label: 'render uniform buffer',
      size: renderUniformsValues.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const simulator = new MLSMPMSimulator(particleBuffer, posvelBuffer, diameter, device, BOX_WIDTH, BOX_HEIGHT, MAX_BOX_DEPTH);
    await simulator.initialize();

    const renderer = new FluidRenderer(device, canvas, presentationFormat, radius, fov, posvelBuffer, renderUniformBuffer);
    await renderer.initialize();

    const camera = new Camera(canvasElement);

    const simulationSettings = {
      isPaused: false,
      dropBunny: () => dropBunny(),
      addParticles: () => addMoreParticles(),
      resetSimulation: () => resetSimulation({ resetTime: true, resetCamera: false }),
    };
    const worldSettings = {
      boxLength: DEFAULT_BOX_LENGTH,
      fluidLength: DEFAULT_FLUID_LENGTH,
    };
    const pistonSettings = {
      pistonEnabled: true,
      minLength: DEFAULT_MIN_LENGTH,
      period: DEFAULT_PERIOD_SECONDS,
      power: DEFAULT_PISTON_POWER,
      pushWidth: DEFAULT_PUSH_WIDTH,
    };
    const cameraSettings = {
      cameraMode: 'orbit',
      resetView: () => resetCameraView(),
    };
    const renderingSettings = {
      showBoundary: true,
      frameLimit: 60,
    };

    const clock = new SimulationClock();
    const pacer = new FramePacer(renderingSettings.frameLimit);
    const frameBudget = new FrameBudget(renderingSettings.frameLimit);
    const gpuTimer = new GPUFrameTimer(device);
    const piston = new PistonMotion(worldSettings.boxLength);
    const gridBoxSize = [BOX_WIDTH, BOX_HEIGHT, MAX_BOX_DEPTH];
    let currentParticleCount = DEFAULT_PARTICLE_COUNT;
    let realBoxSize = [BOX_WIDTH, BOX_HEIGHT, worldSettings.boxLength];
    let uniformsNeedUpdate = true;
    let resizeNeeded = true;
    let capacityNotice = false;
    let simulationSpeed = 1;

    const controllerRefs = {};
    const gui = new dat.GUI();
    const simulationStatus = document.getElementById('simulation-status');

    function updateSimulationStatus() {
      const count = `${simulator.numParticles.toLocaleString()} particles`;
      const waiting = simulator.pendingBunnies
        ? `${simulator.pendingBunnies} ${simulator.pendingBunnies === 1 ? 'bunny' : 'bunnies'} queued · ${simulationSettings.isPaused ? 'P to resume' : 'Waiting for room to drop'}`
        : capacityNotice ? 'Tank is full · Reset Bunnies to drop more' : SIMULATION_HINT;
      const speed = !simulationSettings.isPaused && simulationSpeed < 0.95
        ? ` · ${Math.round(simulationSpeed * 100)}% simulation speed` : '';
      const message = `${waiting} · ${count} · ${frameBudget.targetFPS} FPS target${speed}`;
      if (simulationStatus.textContent !== message) simulationStatus.textContent = message;
    }

    new ResizeObserver(() => { resizeNeeded = true; }).observe(canvas);
    window.addEventListener('resize', () => { resizeNeeded = true; });

    function clampSettings() {
      worldSettings.boxLength = Math.max(BASE_BOX_DEPTH, Math.min(MAX_BOX_DEPTH, worldSettings.boxLength));
      worldSettings.fluidLength = Math.max(40, Math.min(worldSettings.boxLength, worldSettings.fluidLength));
      pistonSettings.minLength = Math.max(60, Math.min(worldSettings.boxLength, pistonSettings.minLength));
      pistonSettings.period = Math.max(0.5, pistonSettings.period);
      pistonSettings.power = Math.max(0.0, Math.min(2.0, pistonSettings.power));
      pistonSettings.pushWidth = Math.max(0.5, Math.min(8.0, pistonSettings.pushWidth));
    }

    function refreshControllerDisplays() {
      Object.values(controllerRefs).forEach((controller) => controller.updateDisplay());
    }

    function getRenderZOffset() {
      return BASE_BOX_DEPTH - worldSettings.boxLength * (1 + SCENE_PULLBACK_RATIO);
    }

    function getCameraTargetZ() {
      return worldSettings.boxLength / 2 + getRenderZOffset();
    }

    function applyLiveSettings() {
      clampSettings();
      simulator.setInitialFluidDepth(worldSettings.fluidLength);
      simulator.setBoundaryCouplingWidth(pistonSettings.pushWidth);
      simulator.setPistonPower(pistonSettings.power);
      renderUniformsViews.render_z_offset[0] = getRenderZOffset();
      renderUniformsViews.box_anchor_z[0] = worldSettings.boxLength;
    }

    function resetCameraView() {
      applyLiveSettings();
      camera.reset(canvasElement, DEFAULT_CAMERA_DISTANCE, [BOX_WIDTH / 2, 65, getCameraTargetZ()], fov, zoomRate);
      camera.setCameraMode(cameraSettings.cameraMode);
      uniformsNeedUpdate = true;
    }

    function resetSimulation({ resetTime = true, resetCamera = true } = {}) {
      applyLiveSettings();
      const activeBoxSize = [BOX_WIDTH, BOX_HEIGHT, worldSettings.boxLength];
      simulator.reset(currentParticleCount, gridBoxSize, activeBoxSize);
      simulationSettings.isPaused = false;
      capacityNotice = false;
      clock.reset();
      pacer.reset();
      frameBudget.setTarget(Number(renderingSettings.frameLimit));
      pacer.setRate(frameBudget.targetFPS);
      renderer.particleBudget = frameBudget.particleBudget;
      resizeNeeded = true;
      realBoxSize = [...activeBoxSize];
      if (resetTime) {
        piston.reset(realBoxSize[2]);
      }
      if (!pistonSettings.pistonEnabled) {
        realBoxSize[2] = worldSettings.boxLength;
      }
      if (resetCamera) {
        resetCameraView();
      }
      renderUniformsViews.box_size.set(realBoxSize);
      renderUniformsViews.render_z_offset[0] = getRenderZOffset();
      renderUniformsViews.box_anchor_z[0] = worldSettings.boxLength;
      device.queue.writeBuffer(renderUniformBuffer, 0, renderUniformsValues);
      uniformsNeedUpdate = false;
      refreshControllerDisplays();
      updateSimulationStatus();
    }

    function dropBunny() {
      capacityNotice = !simulator.addBunny(realBoxSize);
      updateSimulationStatus();
    }

    function addMoreParticles() {
      const centerX = BOX_WIDTH / 2;
      const centerY = BOX_HEIGHT / 2;
      const centerZ = Math.max(10, realBoxSize[2] - 18);
      const sphereRadius = 5;
      const numSphereParticles = 10000;

      capacityNotice = !simulator.addSphere(centerX, centerY, centerZ, sphereRadius, numSphereParticles);
      updateSimulationStatus();
    }

    const simulationFolder = gui.addFolder('Simulation');
    controllerRefs.isPaused = simulationFolder.add(simulationSettings, 'isPaused').name('Pause (P)').onChange((value) => {
      simulationSettings.isPaused = value;
      clock.reset();
      frameBudget.resetCadence();
      pacer.reset();
    });
    simulationFolder.add(simulationSettings, 'dropBunny').name('Drop Bunny (Space)');
    simulationFolder.add(simulationSettings, 'addParticles').name('Add 10,000 Particles');
    simulationFolder.add(simulationSettings, 'resetSimulation').name('Reset Bunnies');
    simulationFolder.open();

    const worldFolder = gui.addFolder('World');
    controllerRefs.boxLength = worldFolder.add(worldSettings, 'boxLength', BASE_BOX_DEPTH, MAX_BOX_DEPTH, 5).name('Box Length').onChange(() => {
      applyLiveSettings();
      uniformsNeedUpdate = true;
      refreshControllerDisplays();
    }).onFinishChange(() => {
      resetSimulation({ resetTime: true, resetCamera: false });
    });
    controllerRefs.fluidLength = worldFolder.add(worldSettings, 'fluidLength', 40, MAX_BOX_DEPTH, 5).name('Fluid Seed').onChange(() => {
      applyLiveSettings();
      refreshControllerDisplays();
    }).onFinishChange(() => {
      resetSimulation({ resetTime: true, resetCamera: false });
    });
    worldFolder.open();

    const pistonFolder = gui.addFolder('Piston Controls');
    controllerRefs.pistonEnabled = pistonFolder.add(pistonSettings, 'pistonEnabled').name('Enable Piston').onChange((value) => {
      pistonSettings.pistonEnabled = value;
      if (!value) {
        realBoxSize[2] = worldSettings.boxLength;
        piston.reset(realBoxSize[2]);
        simulator.changeBoxSize(realBoxSize);
        uniformsNeedUpdate = true;
      }
    });
    controllerRefs.minLength = pistonFolder.add(pistonSettings, 'minLength', 60, MAX_BOX_DEPTH, 5).name('Min Length').onChange(() => {
      applyLiveSettings();
      uniformsNeedUpdate = true;
      refreshControllerDisplays();
    });
    controllerRefs.period = pistonFolder.add(pistonSettings, 'period', 1.0, 16.0, 0.1).name('Period (s)').onChange(() => {
      clampSettings();
      refreshControllerDisplays();
    });
    controllerRefs.power = pistonFolder.add(pistonSettings, 'power', 0.0, 2.0, 0.05).name('Power').onChange(() => {
      applyLiveSettings();
    });
    controllerRefs.pushWidth = pistonFolder.add(pistonSettings, 'pushWidth', 0.5, 8.0, 0.25).name('Push Width').onChange(() => {
      applyLiveSettings();
    });
    pistonFolder.open();

    const cameraFolder = gui.addFolder('Camera');
    controllerRefs.cameraMode = cameraFolder.add(cameraSettings, 'cameraMode', ['orbit', 'coolcal']).name('Camera Mode').onChange((value) => {
      cameraSettings.cameraMode = value;
      camera.setCameraMode(value);
    });
    cameraFolder.add(cameraSettings, 'resetView').name('Reset View');
    cameraFolder.open();

    const renderingFolder = gui.addFolder('Rendering');
    renderingFolder.add(renderingSettings, 'frameLimit', { '30 FPS': 30, '60 FPS': 60, '120 FPS': 120 })
      .name('Frame limit').onChange(value => {
        frameBudget.setTarget(Number(value));
        pacer.setRate(Number(value));
        renderer.particleBudget = frameBudget.particleBudget;
        resizeNeeded = true;
        uniformsNeedUpdate = true;
        clock.reset();
      });
    controllerRefs.showBoundary = renderingFolder.add(renderingSettings, 'showBoundary').name('Show Wall & Piston').onChange((value) => {
      renderingSettings.showBoundary = value;
      renderer.setBoundaryVisible(value);
      uniformsNeedUpdate = true;
    });
    renderingFolder.open();

    document.addEventListener('keydown', function(event) {
      if (event.target?.isContentEditable || event.target?.closest?.('input, textarea, select')) return;
      if (event.code === 'Space') {
        event.preventDefault();
        if (!event.repeat) dropBunny();
        return;
      }
      if (event.repeat) return;
      if (event.key.toLowerCase() === 'p') {
        event.preventDefault();
        simulationSettings.isPaused = !simulationSettings.isPaused;
        clock.reset();
        frameBudget.resetCadence();
        pacer.reset();
        refreshControllerDisplays();
      }
      if (event.key.toLowerCase() === 'g') {
        addMoreParticles();
      }
    });

    let stopped = false;
    const errorLog = document.getElementById('error-reason');
    errorLog.textContent = '';
    function stopWithError(error) {
      stopped = true;
      errorLog.textContent = error instanceof Error ? error.message : String(error);
      console.error(error);
    }
    device.addEventListener('uncapturederror', event => stopWithError(event.error));
    device.lost.then(info => {
      stopWithError(new Error(`WebGPU device lost: ${info.message || info.reason}`));
    });

    resetSimulation({ resetTime: false, resetCamera: true });

    // Start the FPS meter after shader compilation and initial particle uploads.
    const stats = new window.Stats();
    stats.showPanel(0);
    Object.assign(stats.dom.style, { position: 'fixed', left: '0px', top: '0px', zIndex: '100' });
    document.body.appendChild(stats.dom);

    let lastTime = performance.now();
    let inFlight = 0;
    let lastRenderedTime = 0;
    let renderedParticleCount = -1;
    let spawnTask = null;
    let speedSampleStart = performance.now();
    let speedSampleSteps = 0;
    const diagnostics = new URLSearchParams(location.search).has('debug') ? {
      frames: 0, substeps: 0, inFlight: 0, maxInFlight: 0, skippedFrames: 0, frameTimes: [], gpuTimes: [], computeTimes: [], renderTimes: [],
    } : null;
    if (diagnostics) {
      window.fluidDebug = { simulator, renderer, device, camera, clock, piston,
        simulationSettings, worldSettings, pistonSettings, renderingSettings, diagnostics, pacer, frameBudget, gpuTimer,
        reset: () => resetSimulation(), dropBunny,
        resetMeasurements: () => {
          lastRenderedTime = 0;
          Object.assign(diagnostics, { frames: 0, substeps: 0, maxInFlight: inFlight,
            skippedFrames: 0, frameTimes: [], gpuTimes: [], computeTimes: [], renderTimes: [] });
        } };
    }
    document.addEventListener('visibilitychange', () => {
      clock.reset();
      pacer.reset();
      frameBudget.resetCadence();
      lastTime = performance.now();
    });

    function pollSpawns() {
      if (spawnTask || document.hidden || !simulator.pendingBunnies || simulator.elapsedTime < simulator.nextSpawnCheck) return;
      // While this check is outstanding, keep the checked particle positions
      // fixed. It never blocks rendering, camera interaction, or the next RAF.
      spawnTask = simulator.processPendingSpawns();
      spawnTask.then(added => {
        if (added) uniformsNeedUpdate = true;
        updateSimulationStatus();
      }, stopWithError).finally(() => { spawnTask = null; });
    }

    function recordTiming(sample, substeps, particleCount) {
      if (document.hidden || stopped) return;
      const oldRate = frameBudget.targetFPS;
      const oldScale = frameBudget.resolutionScale;
      frameBudget.record(sample, substeps, particleCount, performance.now());
      if (frameBudget.targetFPS !== oldRate) {
        pacer.setRate(frameBudget.targetFPS);
        clock.reset();
      }
      if (frameBudget.resolutionScale !== oldScale) resizeNeeded = true;
      if (renderer.particleBudget !== frameBudget.particleBudget) {
        renderer.particleBudget = frameBudget.particleBudget;
        uniformsNeedUpdate = true;
      }
      if (diagnostics) {
        diagnostics.computeTimes.push(sample.computeMs);
        diagnostics.renderTimes.push(sample.renderMs);
        if (diagnostics.computeTimes.length > 1200) diagnostics.computeTimes.shift();
        if (diagnostics.renderTimes.length > 1200) diagnostics.renderTimes.shift();
      }
    }

    function frame(currentTime) {
      if (stopped) return;
      try {
        const deltaTime = Math.max(0, (currentTime - lastTime) / 1000);
        lastTime = currentTime;
        if (document.hidden) {
          clock.reset();
          return;
        }
        camera.update(Math.min(deltaTime, 0.05));
        clock.addTime(deltaTime, !simulationSettings.isPaused && !spawnTask);
        if (!pacer.isDue(currentTime)) return;
        // A responsive page needs completed GPU frames, not an ever-growing
        // submission queue. Leave room for CPU/GPU overlap, but at most two frames.
        if (inFlight >= 2) {
          if (diagnostics) diagnostics.skippedFrames++;
          return;
        }
        frameBudget.setParticleCount(simulator.numParticles, currentTime);
        updateSimulationStatus();

        if (resizeNeeded) {
          const [width, height] = getRenderSize(canvas.clientWidth, canvas.clientHeight,
            window.devicePixelRatio, device.limits.maxTextureDimension2D, frameBudget.resolutionScale);
          if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
            renderer.resize(width, height);
          }
          renderUniformsViews.texel_size.set([1 / width, 1 / height]);
          camera.resize(canvasElement);
          uniformsNeedUpdate = true;
          resizeNeeded = false;
        }

        const substeps = simulationSettings.isPaused || spawnTask ? 0 : clock.takeSteps(frameBudget.maxSubsteps);
        const boundaries = [];
        for (let step = 0; step < substeps; step++) {
          const state = piston.step(worldSettings.boxLength, pistonSettings);
          realBoxSize[2] = state.depth;
          boundaries.push({ size: [...realBoxSize], velocity: state.velocity });
        }
        if (substeps) uniformsNeedUpdate = true;

        if (uniformsNeedUpdate) {
          renderUniformsViews.box_size.set(realBoxSize);
          renderUniformsViews.render_z_offset[0] = getRenderZOffset();
          renderUniformsViews.box_anchor_z[0] = worldSettings.boxLength;
        }
        const cameraDirty = camera.consumeDirty();
        if (!substeps && !uniformsNeedUpdate && !cameraDirty && renderedParticleCount === simulator.numParticles) return;
        stats.begin();
        if (uniformsNeedUpdate || cameraDirty) device.queue.writeBuffer(renderUniformBuffer, 0, renderUniformsValues);
        uniformsNeedUpdate = false;

        const commandEncoder = device.createCommandEncoder();
        const timing = substeps ? gpuTimer.beginFrame() : null;
        if (substeps) simulator.execute(commandEncoder, substeps, boundaries, timing);
        renderer.execute(context, commandEncoder, simulator.numParticles, timing);
        timing?.resolve(commandEncoder);
        renderedParticleCount = simulator.numParticles;

        const submittedAt = performance.now();
        device.queue.submit([commandEncoder.finish()]);
        pacer.presented(currentTime);
        const previousTarget = frameBudget.targetFPS;
        if (simulationSettings.isPaused || spawnTask) frameBudget.resetCadence();
        else frameBudget.recordPresentation(submittedAt);
        if (frameBudget.targetFPS !== previousTarget) {
          pacer.setRate(frameBudget.targetFPS);
          clock.reset();
        }
        speedSampleSteps += substeps;
        if (submittedAt - speedSampleStart >= 1000) {
          simulationSpeed = Math.min(1, speedSampleSteps / ((submittedAt - speedSampleStart) * 0.12));
          speedSampleStart = submittedAt;
          speedSampleSteps = 0;
        }
        const particleCount = simulator.numParticles;
        const completion = device.queue.onSubmittedWorkDone().then(() => performance.now() - submittedAt);
        if (timing) Promise.all([timing.read(substeps), completion]).then(([sample, elapsed]) => {
          recordTiming({ ...sample, overheadMs: Math.max(0, elapsed - sample.computeMs - sample.renderMs) }, substeps, particleCount);
        }, error => {
          gpuTimer.enabled = false;
          console.warn('GPU timing unavailable; using completion timings.', error);
        });
        inFlight++;
        if (diagnostics) {
          diagnostics.frames++;
          diagnostics.substeps += substeps;
          diagnostics.inFlight = inFlight;
          diagnostics.maxInFlight = Math.max(diagnostics.maxInFlight, inFlight);
          if (lastRenderedTime) diagnostics.frameTimes.push(submittedAt - lastRenderedTime);
          if (diagnostics.frameTimes.length > 1200) diagnostics.frameTimes.shift();
          lastRenderedTime = submittedAt;
        }
        completion.then(elapsed => {
          inFlight--;
          if (!gpuTimer.enabled && substeps) recordTiming({ computeMs: elapsed, renderMs: 0 }, substeps, particleCount);
          if (diagnostics) {
            diagnostics.inFlight = inFlight;
            diagnostics.gpuTimes.push(elapsed);
            if (diagnostics.gpuTimes.length > 1200) diagnostics.gpuTimes.shift();
          }
        }, stopWithError);
        stats.end();
      } catch (error) {
        stopWithError(error);
      } finally {
        if (!stopped) {
          pollSpawns();
          requestAnimationFrame(frame);
        }
      }
    }

    requestAnimationFrame(frame);

  } catch (error) {
    const errorLog = document.getElementById('error-reason');
    const message = error instanceof Error ? error.message : String(error);
    if (errorLog) {
      errorLog.textContent = message;
      errorLog.style.color = 'red';
      errorLog.style.background = 'rgba(255,255,255,0.85)';
      errorLog.style.padding = '8px 12px';
      errorLog.style.borderRadius = '6px';
      errorLog.style.maxWidth = '80vw';
      errorLog.style.zIndex = '9999';
    }
    console.error(error);
  }
}

main();
