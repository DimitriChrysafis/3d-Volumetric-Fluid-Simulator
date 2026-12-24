import math, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import mlx.core as mx
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

here, work = Path(__file__).parent, Path(sys.argv[3])
W, rows, below, samples = 8192, 2048, 160, 4
lat, lon, zoom, tiles, west, turn = 43.728, -110.690, 14, 20, 12, math.radians(305)
work.mkdir(parents=True, exist_ok=True)

px = (lon+180)/360*2**zoom
py = (1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*2**zoom
x0, y0 = round(px)-west, round(py)-tiles//2


def tile(at):
    file = work/f'{x0+at[0]}_{y0+at[1]}.png'
    if not file.exists():
        url = f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{zoom}/{x0+at[0]}/{y0+at[1]}.png'
        file.write_bytes(urllib.request.urlopen(url, timeout=30).read())
    v = np.asarray(Image.open(BytesIO(file.read_bytes())).convert('RGB')).astype('f')
    return v[..., 0]*256+v[..., 1]+v[..., 2]/256-32768


def dome(path):
    head, rest = Path(path).read_bytes().split(b'\n\n', 1)
    line, rest = rest.split(b'\n', 1)
    h, w = int(line.split()[1]), int(line.split()[3])
    assert (h, w) == (4096, 8192)
    out, at = np.zeros((h//2, 4, w), 'u1'), 0
    for y in range(h//2):
        at += 4
        for c in range(4):
            x = 0
            while x < w:
                n = rest[at]
                if n > 128:
                    out[y, c, x:x+n-128] = rest[at+1]
                    x, at = x+n-128, at+2
                else:
                    out[y, c, x:x+n] = np.frombuffer(rest, 'u1', n, at+1)
                    x, at = x+n, at+n+1
    return np.minimum(out[:, :3].transpose(0, 2, 1).astype('f')*np.exp2(out[:, 3].astype('f')-136)[..., None], 24)


with ThreadPoolExecutor(24) as pool:
    found = list(pool.map(tile, [(i, j) for j in range(tiles) for i in range(tiles)]))
height = np.block([[found[j*tiles+i] for i in range(tiles)] for j in range(tiles)])
cx, cy = round((px-x0)*256), round((py-y0)*256)
height = gaussian_filter(height-height[cy, cx], .7)
inputs = [mx.array(v) for v in (height, gaussian_filter(height, 28), dome(sys.argv[1]))]
land, main = (here/'land.metal').read_text().split('// main\n')
kernel = mx.fast.metal_kernel(name='land', input_names=['H', 'A', 'sky', 'view'], output_names=['out'], header=land, source=main)
parts = []
for y in range(0, rows, 32):
    view = mx.array([y, cx, cy, math.cos(turn), math.sin(turn), W, rows, below, 6, samples], dtype=mx.float32)
    part = kernel(inputs=[*inputs, view], template=[], grid=(W, 32, 1), threadgroup=(8, 8, 1), output_shapes=[(32*W*3,)], output_dtypes=[mx.float32])[0]
    mx.eval(part)
    parts.append(np.array(part).reshape(32, W, 3))
v = np.concatenate(parts)
v = v/(v+4)
v = np.where(v < .0031308, 12.92*v, 1.055*np.maximum(v, 1e-9)**(1/2.4)-.055)*255+np.random.default_rng(1).random(v.shape, 'f')-.5
Image.fromarray(np.clip(np.rint(v), 0, 255).astype('u1')).save(sys.argv[2], quality=92, method=4)
