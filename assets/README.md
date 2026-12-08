# Stanford bunny volume

`stanford-bunny-volume.json` is derived from `bunny/reconstruction/bun_zipper.ply`
in [Stanford's bunny archive](https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz).
Credit: **Stanford University Computer Graphics Laboratory**.
The scan and zippered reconstruction are from the
[Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/).
See that page for its research, free redistribution, attribution, and commercial
use conditions; the source model is not covered by any application code license.

The scan's underside holes are capped, then its interior is voxelized at 192
cells along the longest axis. It is rotated around Y so both ears are visible
from the default camera. The JSON stores `size: [x, y, z]` and flat `runs` of
`[y, z, firstX, length]` describing occupied voxels. The particle sampler fills
this volume, preserving the model's proportions and keeping both ears at every
reset. No network download or model parsing is needed at runtime beyond this
bundled 302 KB asset.

To regenerate, download the archive above, extract `bun_zipper.ply`, then run
from the project root (Python standard library only):

```sh
python3 scripts/build_bunny_volume.py /path/to/bun_zipper.ply
```
