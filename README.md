# 3D Volumetric Fluid Simulator

Real-time 3D MLS-MPM WebGPU river rapids simulator scaling up to 16M particles with interactive snap-together wood planks, two-way coupled floating rubber ducks, and toggleable particle / screen-space fluid rendering.

Live demo: <https://dimitrichrysafis.github.io/media/post10/index.html>

[![16M-particle WebGPU river rapids capture](media/demo_16m_poster.jpg)](media/demo_16m.mp4)

Non-WebGPU browsers automatically play the [16M-particle Apple M3 Max capture](media/demo_16m.mp4).

## Benchmarks

Measured Dec 20, 2026 on Apple M3 Max (`1600x1000` headless Chrome, fluid mode, scale `1.0x`, adaptive off):

| Particles | Frame time (ms) | FPS | Notes |
| --- | --- | --- | --- |
| 2M | 4.30-5.12 | 195-233 | `river_default` / `river_ducks` / `river_steep` |
| 8M | 9.64-10.94 | 91-104 | `river_default` / `river_ducks` / `river_steep` |
| 16M | 16.93-18.81 | 53-59.5 | `river_default` / `river_ducks` / `river_steep` |

Memory & reliability: `36.4 B/particle`, `10/10` fallback matrix pass (`default`, `subgroups=0`, `f16=0`, `subgroups=0&f16=0`, and `500K` in both modes), `3,200`-frame growth test pass.

## Run locally

```sh
npm install
npm run serve
```

Open <http://localhost:8000> in a browser with WebGPU enabled.

## Controls

- Drag to orbit, right-click or Shift+drag to pan, scroll to zoom, WASD to glide
- Drag wooden planks to build dams or redirect flow (locked while paused)
- Click the giant mother duck or press `U` to drop a flock of ducks
- `F` toggles Fluid Render mode
- `S` toggles Slow Mode (continuous full-FPS time scale)
- `P` toggles pause, `R` resets the river (keeping planks in place)
- Use the top-right panel for slope (`0-50°`), slow mode speed, particle radius, lighting, and camera mode
