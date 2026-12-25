import gzip, shutil, subprocess, sys
from pathlib import Path
import igl, numpy as np, trimesh
from scipy.ndimage import map_coordinates
bunny, dragon, target, asset = sys.argv[1:]
n, half = 160, .62
axis = (np.arange(n)+.5)/n*2*half-half
z, y, x = np.meshgrid(axis, axis, axis, indexing='ij')
points = np.stack([x, y, z], -1).reshape(-1, 3)


def solid(path):
    mesh = max(trimesh.load(path).split(only_watertight=False), key=lambda m: len(m.faces))
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.apply_scale(1/max(mesh.extents))
    v, f = np.asarray(mesh.vertices, order='F'), np.asarray(mesh.faces, dtype=np.int64, order='F')
    d = igl.point_mesh_squared_distance(points, v, f)[0]**.5
    return np.where(igl.fast_winding_number(v, f, points) > .5, -d, d)


def smin(a, b, k):
    h = np.clip(.5+.5*(b-a)/k, 0, 1)
    return b+(a-b)*h-k*h*(1-h)


def ball(q, center, inverse):
    p = (q-center)*inverse
    a = np.linalg.norm(p, axis=1)
    return a*(a-1)/np.maximum(np.linalg.norm(p*inverse, axis=1), 1e-4)


def duck():
    q = points*2.66+[0, .31, -.01]
    side = np.abs(q)*[1, 0, 0]+q*[0, 1, 1]
    d = ball(q, [0, -.02, -.05], [1.3157895, 1.7857143, 1.0416667])
    d = smin(d, np.linalg.norm(q-[0, .72, .52], axis=1)-.48, .18)
    d = smin(d, ball(q, [0, .34, -.92], [3.125, 3.5714286, 2.3809524]), .16)
    d = smin(d, ball(side, [.64, .04, -.08], [4.1666667, 2.9411765, 1.7857143]), .12)
    beak = smin(ball(q, [0, .66, 1.02], [3.8461538, 8.3333333, 3.3333333]), ball(q, [0, .57, .96], [4.7619048, 11.111111, 4.1666667]), .05)
    eye = np.linalg.norm(side-[.26, .84, .84], axis=1)-.095
    return np.minimum(d, np.minimum(beak, eye))/2.66


fields = [d.reshape(n, n, n).astype('<f4') for d in (solid(bunny), solid(dragon), duck(), np.linalg.norm(points, axis=1)-.5)]
np.array(fields).tofile(target)
m = 128
at = np.stack(np.meshgrid(*[(np.arange(m)+.5)/m*n-.5]*3, indexing='ij'))
small = np.array([map_coordinates(d, at, order=1, mode='nearest') for d in fields[:3]])
v = np.rint(np.clip(small, -.1, .1)*8192).astype('<i4')
q = np.pad(v, ((0, 0), (1, 0), (1, 0), (1, 0)))
p = q[:, 1:, 1:, :-1]+q[:, 1:, :-1, 1:]+q[:, :-1, 1:, 1:]-q[:, 1:, :-1, :-1]-q[:, :-1, 1:, :-1]-q[:, :-1, :-1, 1:]+q[:, :-1, :-1, :-1]
r = v-np.clip(p, -819, 819)
esc = (r <= -128) | (r > 127)
payload = np.where(esc, -128, r).astype('i1').tobytes()+r[esc].astype('<i2').tobytes()
if shutil.which('libdeflate-gzip'):
    Path(asset).write_bytes(subprocess.check_output(['libdeflate-gzip', '-12', '-c'], input=payload))
else:
    with gzip.open(asset, 'wb', 9) as f:
        f.write(payload)
