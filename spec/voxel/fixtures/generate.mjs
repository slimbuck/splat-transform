// Regenerates the voxel format conformance fixtures from their block definitions.
// Run from the repo root: node --import tsx spec/voxel/fixtures/generate.mjs
//
// Each fixture is written as files plus a `<name>.expected.json` holding the grid and every solid
// voxel, computed from the definition (not from the decoder), so readers can check isSolid for
// every voxel in the grid.

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { Vec3 } from 'playcanvas';

import { MemoryFileSystem } from '../../../src/lib/index.js';
import { encodeRGBP } from '../../../src/lib/voxel/block-colour.js';
import { BlockMaskBuffer } from '../../../src/lib/voxel/block-mask-buffer.js';
import { buildSparseOctreeFromBuffer } from '../../../src/lib/writers/sparse-octree.js';
import { writeOctreeFiles } from '../../../src/lib/writers/write-voxel.js';

const outDir = dirname(fileURLToPath(import.meta.url));

// 64-bit block mask from a voxel predicate; bit = z * 16 + y * 4 + x, bits 0-31 in lo
const mask = (pred) => {
    let lo = 0, hi = 0;
    for (let z = 0; z < 4; z++) {
        for (let y = 0; y < 4; y++) {
            for (let x = 0; x < 4; x++) {
                if (!pred(x, y, z)) continue;
                const bit = z * 16 + y * 4 + x;
                if (bit < 32) lo |= 1 << bit;
                else hi |= 1 << (bit - 32);
            }
        }
    }
    return [lo >>> 0, hi >>> 0];
};

const FLOOR = mask((x, y) => y === 0);
const DIAGONAL = mask((x, y, z) => x === y && y === z);
const CORNER = mask((x, y, z) => x === 0 && y === 0 && z === 0);
const FULL_BUT_ONE = mask((x, y, z) => !(x === 3 && y === 3 && z === 3));

// block definitions: fill(bx, by, bz) -> null | 'solid' | [lo, hi]
const fixtures = [
    {
        name: 'empty',
        description: 'No solid voxels: the root is empty and the binary is zero bytes.',
        blocks: [2, 2, 2],
        originBlock: [0, 0, 0],
        fill: () => null
    },
    {
        name: 'solid-root',
        description: 'Every block solid, so the whole tree collapses to a solid root.',
        blocks: [4, 4, 4],
        originBlock: [-2, 0, -2],
        fill: () => 'solid'
    },
    {
        name: 'single-mixed',
        description: 'One mixed block (a floor layer) at a negative origin.',
        blocks: [1, 1, 1],
        originBlock: [-3, 1, 5],
        fill: () => FLOOR
    },
    {
        name: 'two-level',
        description: 'A 5x4x6 grid (depth 3): a solid floor slab, an aligned 2x2x2 solid cluster that collapses to one node, and mixed blocks with distinct masks.',
        blocks: [5, 4, 6],
        originBlock: [-2, -1, 3],
        fill: (bx, by, bz) => {
            if (by === 0) return 'solid';
            if (bx >= 2 && bx < 4 && by >= 2 && by < 4 && bz >= 2 && bz < 4) return 'solid';
            if (bx === 0 && by === 1 && bz === 0) return DIAGONAL;
            if (bx === 4 && by === 2 && bz === 5) return CORNER;
            if (bx === 1 && by === 2 && bz === 4) return FULL_BUT_ONE;
            if (bx === 4 && by === 1 && bz === 1) return FLOOR;
            return null;
        }
    },
    {
        name: 'outside-solid',
        description: 'A closed room: solid walls one block thick around a hollow interior with a mixed floor, written with outside "solid".',
        blocks: [4, 4, 4],
        originBlock: [0, 0, 0],
        outside: 'solid',
        fill: (bx, by, bz) => {
            const wall = bx === 0 || by === 0 || bz === 0 || bx === 3 || by === 3 || bz === 3;
            if (wall) return 'solid';
            return by === 1 ? FLOOR : null;
        }
    }
];

const voxelSize = 0.25;

const blockOf = (f, bx, by, bz) => {
    const [nbx, nby, nbz] = f.blocks;
    if (bx < 0 || by < 0 || bz < 0 || bx >= nbx || by >= nby || bz >= nbz) return null;
    return f.fill(bx, by, bz);
};

const build = (f) => {
    const [nbx, nby, nbz] = f.blocks;
    const buffer = new BlockMaskBuffer();
    const solidVoxels = [];
    for (let bz = 0; bz < nbz; bz++) {
        for (let by = 0; by < nby; by++) {
            for (let bx = 0; bx < nbx; bx++) {
                const v = f.fill(bx, by, bz);
                if (!v) continue;
                const [lo, hi] = v === 'solid' ? [0xffffffff, 0xffffffff] : v;
                buffer.addBlock(bx + nbx * (by + nby * bz), lo, hi);
                for (let bit = 0; bit < 64; bit++) {
                    const set = bit < 32 ? (lo >>> bit) & 1 : (hi >>> (bit - 32)) & 1;
                    if (!set) continue;
                    const x = bit & 3, y = (bit >> 2) & 3, z = bit >> 4;
                    solidVoxels.push([bx * 4 + x, by * 4 + y, bz * 4 + z]);
                }
            }
        }
    }
    solidVoxels.sort((a, b) => a[2] - b[2] || a[1] - b[1] || a[0] - b[0]);
    const bs = 4 * voxelSize;
    const o = f.originBlock;
    const gridBounds = {
        min: new Vec3(o[0] * bs, o[1] * bs, o[2] * bs),
        max: new Vec3((o[0] + nbx) * bs, (o[1] + nby) * bs, (o[2] + nbz) * bs)
    };
    const sceneBounds = { min: gridBounds.min.clone(), max: gridBounds.max.clone() };
    const octree = buildSparseOctreeFromBuffer(buffer, nbx, nby, nbz, gridBounds, sceneBounds, voxelSize);
    return { octree, solidVoxels };
};

const emit = async (filename, octree, info) => {
    const fs = new MemoryFileSystem();
    await writeOctreeFiles(fs, filename, octree, info);
    for (const [name, bytes] of fs.results) {
        writeFileSync(join(outDir, name), bytes);
    }
    return [...fs.results.keys()];
};

const expected = (f, files, version, solidVoxels) => ({
    description: f.description,
    version,
    files,
    voxelSize,
    originBlock: f.originBlock,
    blocks: f.blocks,
    outside: f.outside ?? 'empty',
    solidVoxels
});

mkdirSync(outDir, { recursive: true });
for (const f of fixtures) {
    const { octree, solidVoxels } = build(f);
    const files = await emit(`${f.name}.voxel.json`, octree, { format: '2', outside: f.outside ?? 'empty' });
    writeFileSync(join(outDir, `${f.name}.expected.json`), `${JSON.stringify(expected(f, files, '2.0', solidVoxels))}\n`);
}

// the same two-level tree as a bundle and as a legacy v1.1 pair
const twoLevel = fixtures.find(f => f.name === 'two-level');
const { octree, solidVoxels } = build(twoLevel);
const bundleFiles = await emit('two-level-bundle.voxel', octree, {});
writeFileSync(
    join(outDir, 'two-level-bundle.expected.json'),
    `${JSON.stringify(expected({ ...twoLevel, description: `${twoLevel.description} Written as a .voxel bundle.` }, bundleFiles, '2.0', solidVoxels))}\n`
);
const legacyFiles = await emit('two-level-v1.voxel.json', octree, { format: '1.1' });
writeFileSync(
    join(outDir, 'two-level-v1.expected.json'),
    `${JSON.stringify(expected({ ...twoLevel, description: `${twoLevel.description} Written as a legacy v1.1 pair.` }, legacyFiles, '1.1', solidVoxels))}\n`
);

// collision plus lighting: the outside-solid room for collision, and a separate lighting grid with
// its own origin (a collapsed solid node, a mixed floor, two mixed blocks), RGBP colours for every
// block a ray can hit, and a 4x4 distant map with covered, black-covered and uncovered texels
const lightingDef = {
    blocks: [4, 3, 4],
    originBlock: [-1, 0, -1],
    fill: (bx, by, bz) => {
        if (bx < 2 && by < 2 && bz < 2) return 'solid';
        if (by === 0) return FLOOR;
        if (bx === 3 && by === 1 && bz === 3) return DIAGONAL;
        if (bx === 2 && by === 2 && bz === 1) return CORNER;
        return null;
    }
};
{
    const room = fixtures.find(f => f.name === 'outside-solid');
    const collision = build(room);
    const light = build(lightingDef);
    const [nbx, nby, nbz] = lightingDef.blocks;

    // a block a ray can hit: mixed, or solid with a face neighbour that isn't solid (outside is empty)
    const keys = [];
    const colorList = [];
    for (let bz = 0; bz < nbz; bz++) {
        for (let by = 0; by < nby; by++) {
            for (let bx = 0; bx < nbx; bx++) {
                const v = lightingDef.fill(bx, by, bz);
                if (!v) continue;
                if (v === 'solid') {
                    const n = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
                    if (n.every(([dx, dy, dz]) => blockOf(lightingDef, bx + dx, by + dy, bz + dz) === 'solid')) continue;
                }
                // a bright colour above 1 on the first block exercises the shared multiplier
                const linear = keys.length === 0 ? [3, 1.5, 0.2] : [(bx + 1) / 5, (by + 1) / 4, (bz + 1) / 5];
                keys.push(bx + nbx * (by + nby * bz));
                colorList.push({ block: [bx, by, bz], linear });
            }
        }
    }
    const colors = new Uint8Array(keys.length * 4);
    colorList.forEach((c, i) => {
        encodeRGBP(c.linear[0], c.linear[1], c.linear[2], colors, i * 4);
        c.rgbp = [...colors.subarray(i * 4, i * 4 + 4)];
    });

    const size = 4;
    const distant = new Uint8Array(size * size * 4);
    const texels = [];
    for (let j = 0; j < size; j++) {
        for (let i = 0; i < size; i++) {
            const o = (j * size + i) * 4;
            if (i >= 1 && i <= 2 && j >= 1 && j <= 2) encodeRGBP(0.3, 0.5, 0.9, distant, o);
            else if (i === 0 && j === 0) encodeRGBP(0, 0, 0, distant, o);
            // the octahedral direction of the texel centre, per the spec
            let x = (2 * (i + 0.5)) / size - 1;
            let z = (2 * (j + 0.5)) / size - 1;
            const y = 1 - Math.abs(x) - Math.abs(z);
            if (y < 0) [x, z] = [(1 - Math.abs(z)) * (x >= 0 ? 1 : -1), (1 - Math.abs(x)) * (z >= 0 ? 1 : -1)];
            const len = Math.hypot(x, y, z);
            const rgbp = [...distant.subarray(o, o + 4)];
            texels.push({ i, j, direction: [x / len, y / len, z / len], covered: rgbp.some(b => b !== 0), rgbp });
        }
    }

    const files = await emit('lighting.voxel.json', collision.octree, {
        format: '2',
        outside: 'solid',
        lighting: {
            octree: light.octree,
            colors: { keys: Uint32Array.from(keys), colors },
            distant,
            distantSize: size
        }
    });
    writeFileSync(
        join(outDir, 'lighting.expected.json'),
        `${JSON.stringify({
            ...expected({ ...room, description: 'The outside-solid room for collision, plus lighting voxels on their own grid, RGBP block colours and a 4x4 distant map.' }, files, '2.0', collision.solidVoxels),
            lighting: {
                originBlock: lightingDef.originBlock,
                blocks: lightingDef.blocks,
                solidVoxels: light.solidVoxels,
                colors: colorList,
                distant: { size, texels }
            }
        })}\n`
    );
}

console.log('fixtures written to', outDir);
