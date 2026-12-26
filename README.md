# 3D Volumetric Fluid Simulator

Real-time 3D MLS-MPM fluid in WebGPU. [Open it in your browser](https://dimitrichrysafis.github.io/media/post10/).

### [Live River](https://dimitrichrysafis.github.io/media/post10/)

[![Live River](media/river.gif)](https://dimitrichrysafis.github.io/media/post10/)

### Dam Break: [10M](https://dimitrichrysafis.github.io/media/post10/?scene=dambreak&size=10) · [40M](https://dimitrichrysafis.github.io/media/post10/?scene=dambreak&size=40) · [82M](https://dimitrichrysafis.github.io/media/post10/?scene=dambreak&size=82)

[![Dam Break](media/dam.gif)](https://dimitrichrysafis.github.io/media/post10/?scene=dambreak&size=82)

### [Wave Tank](https://dimitrichrysafis.github.io/media/post10/?scene=waves)

[![Wave Tank](media/waves.gif)](https://dimitrichrysafis.github.io/media/post10/?scene=waves)

## Benchmarks

M3 Max (30-core GPU), Chrome, 1920x1080. The river is simulated live. Dam Break and Wave Tank play back a finished simulation, ray traced live.

| Demo | Particles | Frame | FPS |
| --- | --- | --- | --- |
| Live River | 2M | 3.7 ms | 274 |
| Live River | 8M | 9.8 ms | 102 |
| Dam Break | 10M | 3.3 ms | 305 |
| Dam Break | 40M | 3.5 ms | 283 |
| Dam Break | 82M | 4.2 ms | 238 |
| Wave Tank | 70M | 5.2 ms | 192 |
