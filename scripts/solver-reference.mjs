// Independent scalar reference for small MLS-MPM fixtures. This deliberately
// uses straightforward double-precision arithmetic, not shader-source matching.
const FP = 65536;
const DT = 0.04;
const LIMIT = 8;
const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
function cap(vector) {
    const scale = Math.min(1, LIMIT / Math.max(Math.sqrt(dot(vector, vector)), 1e-6));
    return vector.map(value => value * scale);
}
function neighbors(p, box) {
    const base = p.map(Math.floor);
    const diff = p.map((value, axis) => value - (base[axis] + 0.5));
    const weights = diff.map(d => [0.5 * (0.5 - d) ** 2, 0.75 - d * d, 0.5 * (0.5 + d) ** 2]);
    const result = [];
    for (let x = 0; x < 3; x++) for (let y = 0; y < 3; y++) for (let z = 0; z < 3; z++) {
        const cell = [base[0] + x - 1, base[1] + y - 1, base[2] + z - 1];
        result.push({ index: (cell[0] * box[1] + cell[1]) * box[2] + cell[2],
            weight: weights[0][x] * weights[1][y] * weights[2][z],
            distance: cell.map((value, axis) => value + 0.5 - p[axis]) });
    }
    return result;
}

export function referenceStep(input, gridSize, boxSize = gridSize, wallVelocity = 0, width = 3, power = 0.7) {
    const count = input.length / 20;
    const cells = new Int32Array(gridSize.reduce((a, b) => a * b) * 4);
    const output = input.slice();
    const stencils = [];
    for (let i = 0; i < count; i++) {
        const stencil = neighbors(Array.from(input.subarray(i * 20, i * 20 + 3)), gridSize);
        stencils.push(stencil);
        for (const { index, weight } of stencil) cells[index * 4 + 3] += Math.trunc(weight * input[i * 20 + 3] * FP);
    }
    for (let i = 0; i < count; i++) {
        const o = i * 20;
        const mass = input[o + 3];
        const stencil = stencils[i];
        const density = stencil.reduce((sum, { index, weight }) => sum + cells[index * 4 + 3] / FP * weight, 0);
        const ratio = density / 4;
        const pressure = 3 * Math.max(0, Math.min(ratio, 1.5) ** 5 - 1 + 5 * 1.5 ** 4 * Math.max(0, ratio - 1.5));
        const volume = mass / Math.max(density, 1e-6);
        const c = Array.from({ length: 3 }, (_, row) => Array.from({ length: 3 }, (_, col) => input[o + 8 + col * 4 + row]));
        const stress = c.map((row, r) => row.map((value, col) => (r === col ? -pressure : 0) + 0.1 * (value + c[col][r])));
        for (const { index, weight, distance } of stencil) {
            for (let axis = 0; axis < 3; axis++) {
                const momentum = weight * (mass * (input[o + 4 + axis] + dot(c[axis], distance)) - volume * 4 * DT * dot(stress[axis], distance));
                cells[index * 4 + axis] += Math.trunc(momentum * FP);
            }
        }
    }
    for (let index = 0; index < cells.length / 4; index++) {
        const o = index * 4;
        if (cells[o + 3] <= 0) continue;
        const velocity = Array.from({ length: 3 }, (_, axis) => cells[o + axis] / cells[o + 3]);
        const values = velocity.map((value, axis) => Math.trunc((value + (axis === 1 ? -0.3 * DT : 0)) * FP));
        const xyz = [Math.floor(index / (gridSize[1] * gridSize[2])), Math.floor(index / gridSize[2]) % gridSize[1], index % gridSize[2]];
        for (let axis = 0; axis < 3; axis++) if (xyz[axis] < 2 || xyz[axis] > Math.ceil(boxSize[axis]) - 3) values[axis] = 0;
        const distance = Math.max(boxSize[2] - 4 - xyz[2], 0);
        if (wallVelocity < 0 && distance < width) {
            const influence = Math.min(1, (width - distance) / width * power);
            values[2] = Math.trunc(Math.min(velocity[2], velocity[2] * (1 - influence) + wallVelocity * influence) * FP);
        }
        const bounded = cap(values.map(value => value / FP));
        for (let axis = 0; axis < 3; axis++) cells[o + axis] = Math.trunc(bounded[axis] * FP);
    }
    for (let i = 0; i < count; i++) {
        const o = i * 20;
        let velocity = [0, 0, 0];
        const affine = Array.from({ length: 3 }, () => [0, 0, 0]);
        for (const { index, weight, distance } of stencils[i]) {
            for (let axis = 0; axis < 3; axis++) {
                const weighted = cells[index * 4 + axis] / FP * weight;
                velocity[axis] += weighted;
                for (let col = 0; col < 3; col++) affine[col][axis] += weighted * distance[col] * 4;
            }
        }
        velocity = cap(velocity);
        const flat = cap(affine.flat());
        for (let col = 0; col < 3; col++) affine[col] = flat.slice(col * 3, col * 3 + 3);
        const position = velocity.map((value, axis) => input[o + axis] + value * DT);
        for (let axis = 0; axis < 3; axis++) {
            if (position[axis] < 1.5) {
                position[axis] = 1.5;
                velocity[axis] = Math.max(velocity[axis], 0);
                for (const col of affine) col[axis] = 0;
            }
            if (position[axis] > boxSize[axis] - 2) {
                position[axis] = boxSize[axis] - 2;
                velocity[axis] = Math.min(velocity[axis], axis === 2 ? Math.min(wallVelocity, 0) : 0);
                for (const col of affine) col[axis] = 0;
            }
        }
        velocity = cap(velocity);
        output.set(position, o);
        output.set(velocity, o + 4);
        for (let col = 0; col < 3; col++) output.set(affine[col], o + 8 + col * 4);
    }
    return { particles: output, cells };
}
