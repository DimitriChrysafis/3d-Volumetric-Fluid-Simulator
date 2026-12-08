"""Bake Stanford's bun_zipper.ply into filled voxel runs (Python standard library).

Usage: python3 scripts/build_bunny_volume.py /path/to/bun_zipper.ply
Source: https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def read_mesh(path):
    with path.open() as source:
        vertex_count = face_count = 0
        for line in source:
            if line.startswith("element vertex "):
                vertex_count = int(line.split()[-1])
            elif line.startswith("element face "):
                face_count = int(line.split()[-1])
            elif line.strip() == "end_header":
                break
        vertices = [
            tuple(map(float, next(source).split()[:3])) for _ in range(vertex_count)
        ]
        faces = []
        for _ in range(face_count):
            count, *indices = map(int, next(source).split())
            if count != 3:
                raise ValueError("Expected triangulated ASCII PLY")
            faces.append(tuple(indices))
    return vertices, faces


def close_bottom_holes(vertices, faces):
    # The original scan has holes underneath. Cap each boundary loop so parity
    # filling creates a solid bunny, instead of leaking through its feet.
    edges = Counter()
    for a, b, c in faces:
        edges.update(tuple(sorted(edge)) for edge in ((a, b), (b, c), (c, a)))
    neighbors = defaultdict(list)
    for (a, b), count in edges.items():
        if count == 1:
            neighbors[a].append(b)
            neighbors[b].append(a)
    if any(len(adjacent) != 2 for adjacent in neighbors.values()):
        raise ValueError("Expected simple mesh boundary loops")
    unseen = set(neighbors)
    while unseen:
        start = min(unseen)
        loop = [start]
        previous, current = start, neighbors[start][0]
        while current != start:
            loop.append(current)
            a, b = neighbors[current]
            previous, current = current, b if a == previous else a
        unseen.difference_update(loop)
        center = len(vertices)
        vertices.append(
            tuple(sum(vertices[i][axis] for i in loop) / len(loop) for axis in range(3))
        )
        for a, b in zip(loop, loop[1:] + loop[:1]):
            faces.append((a, b, center))


def voxel_runs(vertices, faces, resolution=192):
    # Turn the scan toward the default orbit camera. Keep Y upright and use
    # cubic voxels so the sampler can scale uniformly without distorting ears.
    angle = math.pi + 1.05
    cosine, sine = math.cos(angle), math.sin(angle)
    vertices = [
        (cosine * x + sine * z, y, -sine * x + cosine * z) for x, y, z in vertices
    ]
    minimum = [min(v[axis] for v in vertices) for axis in range(3)]
    extent = [max(v[axis] for v in vertices) - minimum[axis] for axis in range(3)]
    pitch = max(extent) / resolution
    size = [math.ceil(length / pitch) for length in extent]
    vertices = [tuple((v[a] - minimum[a]) / pitch for a in range(3)) for v in vertices]
    intersections = defaultdict(list)
    for face in faces:
        a, b, c = (vertices[i] for i in face)
        by, bz = b[1] - a[1], b[2] - a[2]
        cy, cz = c[1] - a[1], c[2] - a[2]
        determinant = by * cz - bz * cy
        if abs(determinant) < 1e-10:
            continue
        y_min = max(0, math.ceil(min(a[1], b[1], c[1]) - 0.5))
        y_max = min(size[1] - 1, math.floor(max(a[1], b[1], c[1]) - 0.5))
        z_min = max(0, math.ceil(min(a[2], b[2], c[2]) - 0.5))
        z_max = min(size[2] - 1, math.floor(max(a[2], b[2], c[2]) - 0.5))
        for y in range(y_min, y_max + 1):
            for z in range(z_min, z_max + 1):
                dy, dz = y + 0.5 - a[1], z + 0.5 - a[2]
                u = (dy * cz - dz * cy) / determinant
                v = (by * dz - bz * dy) / determinant
                if u >= -1e-9 and v >= -1e-9 and u + v <= 1 + 1e-9:
                    intersections[y, z].append(
                        a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0])
                    )
    runs = []
    for (y, z), hits in sorted(intersections.items()):
        unique_hits = []
        for hit in sorted(hits):
            if not unique_hits or hit - unique_hits[-1] > 1e-7:
                unique_hits.append(hit)
        if len(unique_hits) % 2:
            raise ValueError(f"Unclosed scanline at {y}, {z}")
        for low, high in zip(unique_hits[::2], unique_hits[1::2]):
            first = max(0, math.ceil(low - 0.5))
            last = min(size[0] - 1, math.floor(high - 0.5))
            if first <= last:
                runs.extend([y, z, first, last - first + 1])
    return {"size": size, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply", type=Path)
    args = parser.parse_args()
    vertices, faces = read_mesh(args.ply)
    close_bottom_holes(vertices, faces)
    volume = voxel_runs(vertices, faces)
    output = Path(__file__).resolve().parents[1] / "assets/stanford-bunny-volume.json"
    output.write_text(json.dumps(volume, separators=(",", ":")) + "\n")
    print(
        f"Wrote {output}: {len(volume['runs']) // 4} runs, {sum(volume['runs'][3::4])} voxels"
    )


if __name__ == "__main__":
    main()
