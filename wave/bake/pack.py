import ctypes, json, struct, subprocess, sys, tempfile, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import map_coordinates

source, target = Path(sys.argv[1]), Path(sys.argv[2])
step = float(sys.argv[3]) if len(sys.argv) > 3 else 1.06
born = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
wide, total, bend, brisk, tilt, calm = 10, 100, 8, 5, .07, .19
meta = json.loads((source/'meta.json').read_text())
index = [tuple(map(int, l.split())) for l in (source/'frames.txt').read_text().splitlines()]
coarse = np.array(meta['field'])//8
span = max(meta['cells'])
order = sorted(range(512), key=lambda i: (i & 7)+(i >> 3 & 7)+(i >> 6))
inv_order = np.argsort(order)
level = np.array([(i & 7)+(i >> 3 & 7)+(i >> 6) for i in order[:total]], 'f')[:, None]
factor = 12
scales = [step*np.where(level < 3, calm*f, 1+tilt*level) for f in (1, factor)]
ramp = dctn(np.arange(8.)-3.5, norm='ortho')
ramp /= ramp[1]
slope = np.eye(512, total, dtype='f')
for a in (1, 8, 64):
    for k in (3, 5, 7):
        slope[order.index(k*a), order.index(a)] = ramp[k]
full, slope = slope, slope[:total]
harmonics, axes = np.nonzero(slope[4:, 1:4])
harmonics += 4
axes += 1
weights = slope[harmonics, axes, None]
nodes = np.stack(np.meshgrid(*[np.linspace(0, 11, bend)]*3, indexing='ij'))


def even(v):
    return np.clip(np.rint(v/2)*2, -126, 126)


def spread(v):
    v = v.reshape(*coarse[::-1], 3)
    known = (v[..., 0] | v[..., 1] | v[..., 2]) != 0
    if not known.any():
        return bytes(known.size)
    nx, ny, nz = coarse
    grid = np.zeros((nz+2, ny+2, nx+2, 3), 'f')
    grid[1:-1, 1:-1, 1:-1] = v
    flat = grid.reshape(-1, 3)
    sy, sz = nx+2, (nx+2)*(ny+2)
    mask = np.pad(known.astype('u1'), 1)
    for _ in range(2):
        n = (mask[:-2, 1:-1, 1:-1]+mask[2:, 1:-1, 1:-1]+mask[1:-1, :-2, 1:-1]+
             mask[1:-1, 2:, 1:-1]+mask[1:-1, 1:-1, :-2]+mask[1:-1, 1:-1, 2:])
        fill = (mask[1:-1, 1:-1, 1:-1] == 0) & (n > 0)
        idx = np.flatnonzero(np.pad(fill, 1))
        if not idx.size:
            break
        sums = flat[idx-sz].astype('d')
        for offset in (-sy, -1, 1, sy, sz):
            sums += flat[idx+offset]
        flat[idx] = sums.astype('f')/n[fill, None]
        mask.ravel()[idx] = 1
    v = grid[1:-1, 1:-1, 1:-1]
    pad = np.zeros((ny, nz+1, nx+1, 3), 'i2')
    pad[:, 1:, 1:] = even(np.rint(v/1000*brisk)).transpose(1, 0, 2, 3)
    v = pad[:, 1:, 1:]
    x, z, xz = pad[:, 1:, :-1], pad[:, :-1, 1:], pad[:, :-1, :-1]
    d = (v-np.clip(x+z-xz, np.minimum(x, z), np.maximum(x, z))).astype('i1')
    a = (d.view('u1') << 1) ^ (d >> 7).view('u1')
    c = np.minimum(a, 5)
    tags = c[..., 0]+c[..., 1]*6+c[..., 2]*36
    return tags.tobytes()+d[a >= 5].tobytes()


def inverse(c):
    field = c[inv_order].reshape(8, 8, 8, -1)
    return idctn(field, axes=(0, 1, 2), norm='ortho', overwrite_x=True).reshape(512, -1).T.copy()


def setup(lib):
    global refine, basis
    refine = ctypes.CDLL(lib).refine
    refine.restype = None
    basis = [inverse(full*s.T) for s in scales]


def quantize(c, i):
    scale = scales[i]
    phi = inverse(c)
    r = c[:total]
    r[harmonics] -= weights*(np.rint(r[axes]/scale[axes])*scale[axes])
    r /= scale
    q = np.rint(r)
    q[4:] = np.sign(r[4:])*np.floor(np.abs(r[4:])+.26)
    q[wide:, np.min(np.abs(phi), axis=1)>.45] = 0
    q = np.ascontiguousarray(q.T)
    penalty = (.12 if i else .1125)*1.12*step**2
    refine(len(q), total, 4 if i else 2, ctypes.c_float(penalty), *[ctypes.c_void_p(x.ctypes.data) for x in (basis[i], phi, q)])
    if np.abs(q[:, wide:]).max(initial=0) > 127 or np.abs(q[:, :wide]).max(initial=0) > (32767//factor if i else 32767):
        raise ValueError('Coefficient overflow, use a larger step')
    return q.T


def sparse(q):
    v = np.ascontiguousarray(q.T, dtype='i1').ravel()
    i = np.flatnonzero(v)
    gaps = np.diff(i, prepend=-1)-1
    runs = gaps.astype('u1')
    long = np.flatnonzero(gaps >= 255)
    if long.size:
        counts, runs[long] = np.divmod(gaps[long], 255)
        runs = np.insert(runs, np.repeat(long, counts), 255)
    return runs.tobytes(), v[i].tobytes()


def zigzag(v):
    return ((v << 1) ^ (v >> 31)).astype('u4')


def planes(v, n):
    return b''.join((v >> 8*i & 255).astype('u1').tobytes() for i in range(n))


def interleave(v):
    v = v.astype('u4')
    for s, m in ((16, 0x030000ff), (8, 0x0300f00f), (4, 0x030c30c3), (2, 0x09249249)):
        v = (v | v << s) & m
    return v


def compress(data, mem=6):
    def encode(strategy):
        z = zlib.compressobj(9, zlib.DEFLATED, 15, mem, strategy)
        return z.compress(data)+z.flush()
    best = min(encode(zlib.Z_FILTERED), encode(zlib.Z_RLE), key=len)
    if len(data) < 24*1024:
        best = min(best, zlib.compress(data, 9), key=len)
    return best


def roughness(c):
    c[harmonics] -= weights*c[axes]
    c[4:] *= c[4:]
    return np.sum(c[4:], axis=0) > 2.8**2


def pack(k):
    with open(source/'frames.raw', 'rb') as f:
        offset, length = index[k]
        f.seek(offset)
        size = int.from_bytes(f.read(8), 'little')
        raw = zlib.decompress(f.read(max(0, length-8)), bufsize=min(size, 64 << 20))
    nb, births, bricks, lattice, bodies = struct.unpack('5I', raw[:20])
    at = 24
    sign = np.frombuffer(raw, 'i1', bricks, at).copy(); at += bricks
    vel = np.frombuffer(raw, '<i2', bricks*3, at).reshape(-1, 3); at += bricks*6
    birth = np.frombuffer(raw, '<f4', births*8, at).reshape(-1, 8); at += births*32
    pose, soft = b'', []
    for _ in range(bodies):
        pose += raw[at:at+60]; at += 60
        e = np.frombuffer(raw, '<i2', lattice**3*3, at).reshape(lattice, lattice, lattice, 3); at += lattice**3*6
        soft.append(np.stack([map_coordinates(e[..., a].astype('f'), nodes, order=1) for a in range(3)]))
    soft = zigzag((np.rint(np.rint(np.array(soft)/40)/2)*2).astype('i4').ravel())
    ids = np.frombuffer(raw, '<u4', nb, at); at += nb*4
    if not np.array_equal(ids, np.flatnonzero(sign == 0)):
        raise ValueError('Inconsistent brick order')
    c = np.frombuffer(raw, '<i2', nb*512, at).reshape(512, nb)
    groups = np.array_split(c[:total], max(1, (nb+511)//512), axis=1)
    rough = np.concatenate([roughness(np.multiply(a, meta['step'], dtype='f')) for a in groups])
    sign[ids[rough]] = 2
    low = np.empty((wide, nb), 'i2')
    tail = np.empty((total-wide, nb), 'i1', order='F')
    chunk = 224
    for i, mask in enumerate((~rough, rough)):
        cols = np.flatnonzero(mask)
        for start in range(0, len(cols), chunk):
            batch = cols[start:start+chunk]
            q = quantize(np.multiply(c[:, batch], meta['step'], dtype='f'), i)
            low[:, batch] = q[:wide]
            tail[:, batch] = q[wide:]
    runs, high = sparse(tail)
    del tail
    birth = birth[np.random.default_rng(k).choice(births, min(births, born), replace=False)]
    x = np.clip(birth[:, :3]/span*1024, 0, 1023).astype('u4') & 1022
    code = interleave(x[:, 0]) | interleave(x[:, 1]) << 1 | interleave(x[:, 2]) << 2
    o = np.argsort(code)
    speed = even(np.clip(np.rint(birth[o, 4:7]*4), -127, 127)).astype('i1').T
    speed = np.diff(speed, axis=1, prepend=0).astype('i1')
    parts = [
        struct.pack('<3I', nb, len(birth), births)+raw[20:24]+pose,
        planes(soft, 2),
        runs,
        planes(np.diff(code[o], prepend=0).astype('u4'), 4)+speed.tobytes()+birth[o, 3].astype('u1').tobytes(),
        planes(zigzag(low.astype('i4')), 2),
        high,
        spread(vel),
        sign,
    ]
    return [compress(p, 8 if i in (2, 5) else 6) for i, p in enumerate(parts)], nb


def build(lib):
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob('*.wave'):
        old.unlink()
    group = 10
    table, blob, names, share, many = [], bytearray(), [], np.zeros(8), 0
    with ProcessPoolExecutor(6, initializer=setup, initargs=(lib,)) as pool:
        for k, (data, nb) in enumerate(pool.map(pack, range(len(index)), chunksize=4)):
            table.append([len(d) for d in data])
            share += table[-1]
            many += nb
            for part in data:
                blob.extend(part)
            if k == 0:
                (target/'first.wave').write_bytes(blob)
            if k % group == group-1 or k == len(index)-1:
                (target/f'{len(names):03}.wave').write_bytes(blob)
                names.append(len(blob))
                blob.clear()
    packed = [[table[0][i]]+[table[k][i]-table[k-1][i] for k in range(1, len(table))] for i in range(8)] if table else []
    meta.update({'step': step, 'tilt': tilt, 'calm': calm, 'factor': factor, 'wide': wide, 'total': total, 'bend': bend, 'brisk': brisk, 'frames': len(index), 'first': 1, 'group': group, 'packed': packed, 'chunks': names})
    (target/'frames.json').write_text(json.dumps(meta, separators=(',', ':')))
    print(len(index), 'frames', sum(names)/1e6, 'MB', many/len(index), 'bricks')
    print(dict(zip(['pose', 'bend', 'runs', 'births', 'low', 'high', 'flow', 'sign'], (share/len(index)/1e3).round(2))), 'KB per frame')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        lib = str(Path(tmp)/'refine.so')
        subprocess.run(['c++', '-std=c++17', '-O3', '-ffast-math', '-shared', Path(__file__).with_name('refine.cpp'), '-o', lib], check=True)
        build(lib)
