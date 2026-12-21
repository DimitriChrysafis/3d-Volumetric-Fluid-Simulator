# 3D Volumetric Fluid Simulator

The interactive river at `/` runs an MLS-MPM fluid simulation in WebGPU. Build a dam with wooden planks, drop rubber ducks into the current, and switch between individual particles and a continuous water surface. The river supports up to 16 million particles on compatible GPUs.

[Open the interactive river](https://dimitrichrysafis.github.io/media/post10/index.html)

## Alpine dam break

[![Glacial water surging through an Alpine dam beneath snow-covered peaks](media/demo_16m_poster.jpg)](media/demo_16m.mp4)

The [14-second video](media/demo_16m.mp4) follows the surge through a rocky gorge as the spillway gates drop. It was rendered offline on an Apple M3 Max at native **2560×1440 and 60 fps**, with **16,000,000 active particles from frame 1** through frame 840. Browsers without WebGPU play this video automatically.

Open `/?scene=alpine` to run the same camera loop in WebGPU. Playback speed depends on the GPU, which must support 256 MB storage buffers. The sky and water reflections use the 8K Pizzo Pernice panorama from tidal-mpm.

## Interactive river benchmarks

Measured Dec 20, 2026 on Apple M3 Max in headless Chrome at `1600x1000` in fluid mode with `1.0x` scale and adaptive resolution off.

| Particles | Frame time (ms) | FPS | Notes |
| --- | --- | --- | --- |
| 2M | 4.30-5.12 | 195-233 | `river_default` / `river_ducks` / `river_steep` |
| 8M | 9.64-10.94 | 91-104 | `river_default` / `river_ducks` / `river_steep` |
| 16M | 16.93-18.81 | 53-59.5 | `river_default` / `river_ducks` / `river_steep` |

The river used `36.4 B/particle` and passed the 3,200-frame growth test. All 10 fallback checks passed across both rendering modes with default settings, subgroups disabled, f16 disabled, both disabled, and 500K particles.

## Run locally

```sh
npm install
npm run serve
```

Open the [interactive river](http://localhost:8000/) or [Alpine dam break](http://localhost:8000/?scene=alpine) in a browser with WebGPU enabled.

For offline capture, set the viewport to 2560×1440 with device scale factor 1 before navigating to `index.html?scene=alpine&capture=1`. Wait for `window.__riverBench`, then call `await __riverBench.stepCaptureFrame(1 / 60, true)` per frame. Pass `false` as the second argument to simulate without drawing. Use `__riverBench.resetRiver()` to restart.

## Interactive river controls

- Drag to orbit, right-click or Shift+drag to pan, scroll to zoom, WASD to glide
- Drag wooden planks to build dams or redirect flow (locked while paused)
- Click the giant mother duck or press `U` to drop a flock of ducks
- `F` toggles Fluid Render mode
- `S` toggles Slow Mode (continuous full-FPS time scale)
- `P` toggles pause, `R` resets the river (keeping planks in place)
- Use the top-right panel for slope (`0-50°`), slow mode speed, particle radius, lighting, and camera mode
