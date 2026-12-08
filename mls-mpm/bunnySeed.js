// Filled voxel runs baked from Stanford's bun_zipper.ply; see assets/README.md.
export const INITIAL_BUNNY_COUNT = 5;
export const BUNNY_MARGIN = 6;

export function getBunnyLayout(volume, boxSize, seedDepth) {
    const { size } = volume;
    const singleScale = Math.min(
        (boxSize[0] - 2 * BUNNY_MARGIN) / size[0],
        (boxSize[1] - 2 * BUNNY_MARGIN) / size[1],
        (Math.min(seedDepth, boxSize[2]) - 2 * BUNNY_MARGIN) / size[2],
    );
    // Volume scales cubically: five copies together occupy the old volume.
    const scale = singleScale / Math.cbrt(INITIAL_BUNNY_COUNT);
    // Prefer a single horizontal group. For a shorter tank, use raised rows
    // or a quarter-turn instead of shrinking the bunnies and losing volume.
    const sideMargin = 1.5; // Particle centers stay inside the grid boundary.
    const gap = 0.25;
    const layerGap = 4;
    for (const quarterTurn of [false, true]) {
        const orientedSize = quarterTurn ? [size[2], size[1], size[0]] : size;
        const [width, height, depth] = orientedSize.map(length => length * scale);
        const columns = Math.min(INITIAL_BUNNY_COUNT, Math.floor((boxSize[0] - 2 * sideMargin + gap) / (width + gap)));
        const rows = Math.min(
            Math.ceil(INITIAL_BUNNY_COUNT / columns),
            Math.floor((boxSize[2] - 2 * sideMargin + gap) / (depth + gap)),
        );
        if (columns < 1 || rows < 1) continue;
        const layers = Math.ceil(INITIAL_BUNNY_COUNT / (columns * rows));
        const groupHeight = layers * height + (layers - 1) * layerGap;
        const baseY = Math.min(70, boxSize[1] - BUNNY_MARGIN - groupHeight);
        if (baseY < BUNNY_MARGIN) continue;
        const origins = [];
        for (let i = 0; i < INITIAL_BUNNY_COUNT; i++) {
            const layer = Math.floor(i / (columns * rows));
            const row = Math.floor(i / columns) % rows;
            const inRow = Math.min(columns, INITIAL_BUNNY_COUNT - (layer * rows + row) * columns);
            const columnFraction = inRow === 1 ? 0.5 : (i % columns) / (inRow - 1);
            const rowFraction = rows === 1 ? 0.5 : row / (rows - 1);
            origins.push([
                sideMargin + columnFraction * (boxSize[0] - 2 * sideMargin - width),
                baseY + layer * (height + layerGap),
                sideMargin + rowFraction * (boxSize[2] - 2 * sideMargin - depth),
            ]);
        }
        return { scale, origins, quarterTurn };
    }
    throw new Error('The bunny group does not fit in the tank.');
}

export function createBunnyPositions(volume, count, scale, origin, quarterTurn = false) {
    const { runs } = volume;
    let voxelCount = 0;
    for (let i = 3; i < runs.length; i += 4) voxelCount += runs[i];

    // Stratify across the entire volume: stopping a grid traversal at `count`
    // would cut off the ears. A fixed jitter seed makes resets repeatable.
    let randomState = 0x12345678;
    function random() {
        randomState ^= randomState << 13;
        randomState ^= randomState >>> 17;
        randomState ^= randomState << 5;
        return (randomState >>> 0) / 0x100000000;
    }

    const positions = new Float32Array(count * 3);
    let run = 0;
    let runStart = 0;
    for (let i = 0; i < count; i++) {
        const voxel = (i + 0.5) * voxelCount / count;
        while (voxel >= runStart + runs[run + 3]) {
            runStart += runs[run + 3];
            run += 4;
        }
        const x = runs[run + 2] + Math.floor(voxel - runStart) + random();
        const y = runs[run] + random();
        const z = runs[run + 1] + random();
        positions[i * 3] = origin[0] + (quarterTurn ? z : x) * scale;
        positions[i * 3 + 1] = origin[1] + y * scale;
        positions[i * 3 + 2] = origin[2] + (quarterTurn ? volume.size[0] - x : z) * scale;
    }
    return positions;
}
