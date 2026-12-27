# 3D Volumetric Fluid Simulator

3D water in the browser, up to 82 million particles. WebGPU, no install.

### Dam Break: [10M](https://dimitrichrysafis.github.io/media/post10/?scene=dambreak&size=10) · [40M](https://dimitrichrysafis.github.io/media/post10/?scene=dambreak&size=40) · [82M](https://dimitrichrysafis.github.io/media/post10/?scene=dambreak&size=82)

[![Dam Break](media/dam.gif)](https://dimitrichrysafis.github.io/media/post10/?scene=dambreak&size=82)

### [Live River](https://dimitrichrysafis.github.io/media/post10/)

[![Live River](media/river.gif)](https://dimitrichrysafis.github.io/media/post10/)

### [Wave Tank](https://dimitrichrysafis.github.io/media/post10/?scene=waves)

[![Wave Tank](media/waves.gif)](https://dimitrichrysafis.github.io/media/post10/?scene=waves)

## Benchmarks

M3 Max (30-core GPU), Chrome, 1920x1080. The river is simulated live. Dam Break and Wave Tank play back a finished simulation, ray traced live.

| Demo | Particles | Frame | FPS |
| --- | --- | --- | --- |
| Dam Break | 10M | 3.3 ms | 305 |
| Dam Break | 40M | 3.5 ms | 283 |
| Dam Break | 82M | 4.2 ms | 238 |
| Live River | 2M | 3.7 ms | 274 |
| Live River | 8M | 9.8 ms | 102 |
| Wave Tank | 70M | 5.2 ms | 192 |

## Run it

```sh
npm run serve
```

Open `http://localhost:8000` in a browser with WebGPU. Drag to look around, **V** to fly, **P** to pause, **R** to restart.

[How to bake your own simulation](wave/README.md)

## Technical breakdown

Coming soon.
