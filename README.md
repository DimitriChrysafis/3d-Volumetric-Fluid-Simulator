# 3D Volumetric Fluid Simulator

Real-time 3D MLS-MPM WebGPU river rapids simulator running 2M particles with interactive snap-together wood planks, two-way coupled floating rubber ducks, and toggleable particle / screen-space fluid rendering.

Live demo: <https://dimitrichrysafis.github.io/media/post10/index.html>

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
