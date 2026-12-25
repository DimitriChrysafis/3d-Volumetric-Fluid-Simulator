# 3D Volumetric Fluid Simulator

![A wave crosses the tank after the last dam sinks](media/dambreak.jpg)

Run `npm run serve` and open [the live river](http://localhost:8000/). The WebGPU river starts in Particles mode against a white studio background. Move the wooden planks, drop ducks into the current, or press **F** to render water.

The **Pre-simulated demos** button at the top of the page opens two larger simulations. They were computed offline by the same MLS-MPM method and are ray traced live in the browser, so you can orbit, fly, scrub and slow them down.

- [Dam Break](http://localhost:8000/?scene=dambreak): a dragon, a bunny and a bowling ball drop into a dry tank, then three dams sink one after another. 60 seconds, in 10, 40 or 82 million particles.
- [Wave Tank](http://localhost:8000/?scene=waves): a moving wall sends breaking waves up a ramp. 56 seconds, 70 million particles.

Both are described in [wave/README.md](wave/README.md). Browsers without WebGPU get a video of the dam break instead.

## Interactive river benchmarks

Measured Dec 20, 2026 on Apple M3 Max in headless Chrome at `1600x1000` in fluid mode with `1.0x` scale and adaptive resolution off.

| Particles | Frame time (ms) | FPS | Notes |
| --- | --- | --- | --- |
| 2M | 4.30-5.12 | 195-233 | `river_default` / `river_ducks` / `river_steep` |
| 8M | 9.64-10.94 | 91-104 | `river_default` / `river_ducks` / `river_steep` |
| 16M | 16.93-18.81 | 53-59.5 | `river_default` / `river_ducks` / `river_steep` |

The river used `36.4 B/particle` and passed the 3,200-frame growth test. All 10 fallback checks passed across both rendering modes with default settings, subgroups disabled, f16 disabled, both disabled, and 500K particles.

## Interactive river controls

- Drag to orbit, right-click or Shift+drag to pan, scroll to zoom, arrow keys to glide
- Press `M` to enable Move Blocks, then drag wooden planks to build dams or redirect flow. Planks lock while paused.
- Click the giant mother duck or press `U` to drop a flock of ducks
- `F` toggles Fluid Render mode
- `S` toggles Slow Mode (continuous full-FPS time scale)
- `A` adds 1M particles, `V` switches between orbit and fly, `P` toggles pause, `R` resets the river (keeping planks in place)
- Use the top-right panel for render scale (defaults to Auto), fast smooth, slope (`0-50°`), slow mode speed, particle radius, lighting, and camera mode
