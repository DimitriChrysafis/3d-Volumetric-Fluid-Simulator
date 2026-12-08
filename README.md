# 3D Volumetric Fluid Simulator

WebGPU fluid simulator synchronized from the GitHub Pages demo in
`dimitrichrysafis.github.io/media/post10`.

## Run locally

```sh
npm install
npm run serve
```

Open <http://localhost:8000> in a browser with WebGPU support enabled.

The 400,000 fluid particles start as **five smaller Stanford bunnies** dropping
together. Each bunny has 80,000 particles and one-fifth of the previous single
bunny's volume, preserving the total fluid volume and density.

Press **Space** or click **Drop Bunny (Space)** to drop another small bunny from
above. Each press adds one complete 80,000-particle bunny; holding Space does not
repeat. Drops wait for clear space above the fluid. Rapid presses queue complete
bunnies, and the status bar shows the queue and active particle count. Queued
drops reserve capacity; the one-million-particle limit is never exceeded. When
there is no capacity for a complete bunny, reset to add more.
**P** toggles pause, and **Reset Bunnies** restores the five-bunny drop and runs
it immediately. **Fluid Seed** scales the bunnies uniformly. In the free camera
mode, **E** moves up; Space is reserved for bunny drops.

Rendering defaults to a **60 FPS target**. The Rendering controls also offer
30 and 120 FPS. GPU timings determine whether one or two fixed physics steps
fit in each frame, with headroom for drawing and browser overhead. Adding
particles immediately lowers that work budget; sustained spare capacity is
required before increasing it again. Overload first reduces drawing resolution
and visible particle samples, then lowers the FPS target if necessary. The status
bar shows the actual target and any reduction in simulation speed. The FPS meter
continues to count submitted frames.

The fluid and piston share fixed physics steps. Under sustained load they slow
together without increasing the step size or letting the piston jump through the
fluid. Very fast piston settings are limited to a safe wall speed. Hidden tabs
stop advancing and paused scenes only redraw when something changes. At most
two rendered frames can be outstanding on the GPU. Rendering uses up to 1.5×
display resolution with a 3.7-million-pixel budget. It samples across the entire
fluid when drawing 200,000–400,000 particles; all particles still participate in
physics. Bunny drops reuse a GPU seed, avoiding large allocations and uploads
on the main thread. Occupancy checks run asynchronously while physics is held
still, so the camera and drawing remain responsive.

## Verification

```sh
npm test
npm run test:gpu
```

The first command runs timing, frame pacing, load adaptation, resizing, spawn
capacity, and reset regressions.
The second requires Deno with WebGPU support and runs 1,800 frames of the real
GPU solver, queuing seven additional bunnies (960,000 particles total). It reads
back particle and grid state to check bounds, finite values, speed/affine limits,
mass overflow, and GPU errors. Its timing is compute completion time, not browser
FPS. Additional stress options are documented in `scripts/stress-fluid.mjs`.
For browser profiling, open `http://localhost:8000/?debug` and use
`fluidDebug.resetMeasurements()` followed by `fluidDebug.diagnostics` to inspect
rendered frame intervals, GPU completion latency, physics/drawing timings, and
outstanding frame counts. `fluidDebug.frameBudget` reports the current work
budget and target. Compare one-second FPS windows and frame-time percentiles at
full load; an average FPS increase alone does not establish smooth frame pacing.

On an Apple M3 Max in BrowserOS, a 30-second run at 1,000,000 particles measured
56.6–60.9 FPS in one-second windows (median 60). Median submitted-frame spacing
was 16.7 ms and the 95th percentile was 25.0 ms; occasional scheduling stalls
remain. The controller used one physics step per frame (about half simulation
speed), a 0.7 resolution scale and 200,000 drawn samples for this load.

The 1,800-frame GPU run completed all seven queued drops without invalid values,
escaped particles, negative grid masses, or validation errors. Browser readback
also passed at 1,000,000 particles. Actual frame timing depends on browser and
system scheduling; excess wall time is discarded without changing the solver's
step size.

The bundled bunny volume comes from the Stanford University Computer Graphics
Laboratory's [3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/).
See [asset credits and regeneration](assets/README.md).
