# Pre-computed demos

**Dam Break.** A dragon, a bunny and a bowling ball drop into the dry middle of a 27 metre tank. The dragon and the bunny are soft and bounce, and the ball is solid and sinks. Then three concrete dams sink into the floor at 3, 14 and 27 seconds, and the rubber ducks floating behind them ride out with the water. The last dam holds back a raised lake on a slope, so its water rushes downhill and crosses the whole tank.

**Wave Tank.** A column of water collapses into a 16 metre tank and sweeps a dragon, a bunny and a duck up a ramp. A moving wall then keeps sending breaking waves through the tank while three more ducks and a second bunny drop in.

The simulations run offline. The browser ray traces the result live. From the repository root:

```sh
npm run serve
```

Open `http://localhost:8000/?scene=dambreak` or `http://localhost:8000/?scene=waves`, or use the **Live / Calculated** switch at the top of the page, which starts with the 40M dam break. The camera and controls are the river's: **P** pauses, **V** switches between orbit and fly, **R** restarts. Pause and hold still, and the picture keeps refining for about a second.

**Ultra Real** is optional in Dam Break and Wave Tank. It adds finer ripples, whitewater and wet marks that fade from the glass and floor. The player keeps full reflections and refraction during motion, which uses more GPU time. Add `&ultra=1` to either demo URL to start with it on. The setting carries between calculated demos. Live River keeps its standard controls and rendering.

Needs WebGPU. Phones start with the 10M dam break at a lower resolution.

## How it works

1. **Simulate.** `bake/solver.metal` is an MLS-MPM solver in the style of the live river: quadratic kernels, APIC transfers with a 98% FLIP blend, a weakly compressible water model and fixed-point scatter. The bodies are elastic jelly on the same grid, so the coupling goes both ways. Each one measures its stretch against its original shape, so it can be thrown around and still spring back. The bowling ball is rigid. The dams are moving solid boundaries on that grid.
2. **Reconstruct.** 30 times a second, every particle is splatted into a field that becomes a signed distance to the water surface.
3. **Compress.** Bricks of 8x8x8 voxels near the surface go through a 3D cosine transform and are quantized. Velocity, foam births and the bend of each body are stored beside them.
4. **Render.** WebGPU decodes the bricks, moves the surface along the flow between stored frames and traces rays through it with refraction, total internal reflection and absorption. About 1 million photons per frame make the caustics. Up to 2 million foam, bubble and spray particles run live on the baked flow.

The tank stands on a concrete slab in front of the Teton Range. `bake/sky.py` ray marches real elevation data with meadow, forest and snow under a photographed sky, and saves one panorama. The slab and the meadow around it are drawn live.

## Rebuild

`bake/shapes.py` needs NumPy, SciPy, trimesh and libigl. `bake/sky.py` needs MLX on Apple silicon, NumPy, SciPy, Pillow and the 8K [Kloofendal 48d Partly Cloudy](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky) sky from Poly Haven (CC0). It downloads its terrain from the public [Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) set. The sun in `gpu.js` matches that sky. `bake/pack.py` needs NumPy, SciPy and a C++ compiler. Set the two mesh paths to your copies of the Stanford Bunny and XYZ RGB Dragon.

```sh
cd wave
out=$HOME/Developer/wave-bakes
bash bake/build.sh $out/build
python3 bake/sky.py path/to/sky.hdr assets/sky.webp $out/terrain
python3 bake/shapes.py path/to/bunny.obj path/to/dragon.obj $out/shapes.sdf assets/shapes3.gz
$out/build/bake dir=$out/final shapes=$out/shapes.sdf dx=.02
python3 bake/pack.py $out/final data
$out/build/bake scene=dam dir=$out/dam shapes=$out/shapes.sdf dx=.0379 every=10 seconds=60
python3 bake/pack.py $out/dam dam
$out/build/bake scene=dam dir=$out/dam_40m shapes=$out/shapes.sdf dx=.0485 every=10 seconds=60
python3 bake/pack.py $out/dam_40m dam_40m
$out/build/bake scene=dam dir=$out/dam_10m shapes=$out/shapes.sdf dx=.0758 every=10 seconds=60
python3 bake/pack.py $out/dam_10m dam_10m
```

The packed folders are not in this repo. The page loads them from `https://fluid-data.pages.dev/`. To watch a local build, run `npm run serve` in the repo root and open `http://localhost:8000/?scene=dambreak&data=wave/dam_40m/`.

The wave tank is 67.7 million water and 2.7 million jelly particles over 1,681 frames. It took 7 hours 46 minutes on an M3 Max shared with other work and packs to 135 MB in 169 files, none over 2 MB. Playing it back without pauses needs about 20 Mbps.

The dam break comes in three sizes over the same 1,801 frames, picked with `?size=10`, `40` or `82`:

| Size | Particles | Download | Steady playback |
| --- | --- | --- | --- |
| 10M | 10.2 million | 28 MB | 4 Mbps |
| 40M | 38.9 million | 56 MB | 8 Mbps |
| 82M | 81.9 million | 88 MB | 12 Mbps |

The 82M one took 7 hours 10 minutes on the M3 Max. The 40M one took 35 minutes on a rented RTX PRO 6000. No file is over 1 MB.

On an M3 Max the 82M dam break runs at 60 FPS at 3024x1720, also at double speed.

Try `dx=.05` first. It finishes in a few minutes. Cost grows with the fourth power of resolution.

Long bakes can save their state with `checkpoint=60`, in frames. Run the same command with `resume=1` to continue after an interruption.

## Rebuild on an Nvidia GPU

`bake/cuda` is the same solver in CUDA, with the same options and output files. It needs CUDA 12.8 and zlib.

```sh
nvcc -std=c++20 -O3 -arch=native -x cu bake/cuda/main.cpp -lz -o $out/bake-cuda
$out/bake-cuda scene=dam dir=$out/dam shapes=$out/shapes.sdf dx=.0379 every=10 seconds=60 checkpoint=60
```

`bake/cuda/cloud.py` runs it on a rented GPU through [Modal](https://modal.com). Sign in once with `uvx modal setup`, and set a usage limit in Modal's settings before the first run.

```sh
cd bake/cuda
uvx modal run cloud.py::test --shapes $out/shapes.sdf
uvx modal run -d cloud.py::render --run dam --gpu RTX-PRO-6000 --hours 2.5 --shapes $out/shapes.sdf
uvx modal run cloud.py::pack --run dam
uvx modal volume get wave-bakes dam_web $out/
uvx modal volume rm -r wave-bakes dam
```

`test` takes about a minute. `render` never runs past `--hours` and never retries by itself. If it stops early, run the same command again and it continues from the last checkpoint. Saved files cost money until they are deleted.
