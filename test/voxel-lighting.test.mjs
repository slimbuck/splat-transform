/**
 * Voxel v2 lighting: the lighting file round trip, RGBP encoding, the octahedral mapping, the
 * surface-voxel mask, and block colouring with inference for blocks that have no measured colour.
 */

import { describe, it } from 'node:test';
import assert from 'node:assert';

import { Vec3 } from 'playcanvas';

import { MemoryFileSystem, MemoryReadFileSystem, ZipReadFileSystem, readVoxel } from '../src/lib/index.js';
import { bufferOccupancy, colourFinalGrid, encodeRGBP, faceMasks, gridOccupancy } from '../src/lib/voxel/block-colour.js';
import { BlockMaskBuffer } from '../src/lib/voxel/block-mask-buffer.js';
import { octDecode, octEncode } from '../src/lib/voxel/distant-map.js';
import { SparseVoxelGrid } from '../src/lib/voxel/sparse-voxel-grid.js';
import { buildBlockLookup } from '../src/lib/voxel/voxel-query.js';
import { buildSparseOctreeFromBuffer } from '../src/lib/writers/sparse-octree.js';
import { writeOctreeFiles } from '../src/lib/writers/write-voxel.js';

const decoder = new TextDecoder();

// grid from block definitions: fill(bx, by, bz) -> null | 'solid' | [lo, hi]
const makeGrid = (nb, fill) => {
    const [nbx, nby, nbz] = nb;
    const buffer = new BlockMaskBuffer();
    for (let bz = 0; bz < nbz; bz++) {
        for (let by = 0; by < nby; by++) {
            for (let bx = 0; bx < nbx; bx++) {
                const v = fill(bx, by, bz);
                if (!v) continue;
                const [lo, hi] = v === 'solid' ? [0xffffffff, 0xffffffff] : v;
                buffer.addBlock(bx + nbx * (by + nby * bz), lo >>> 0, hi >>> 0);
            }
        }
    }
    return { buffer, grid: SparseVoxelGrid.fromBuffer(buffer, nbx * 4, nby * 4, nbz * 4) };
};

const FLOOR = [0x000f000f, 0x000f000f]; // y = 0 layer of a block

const decodeRGBP = (r, g, b, p) => [r, g, b].map((c) => ((c / 255) * (8 - (7 * p) / 255)) ** 2);

const octree = (nb, fill, origin = [0, 0, 0]) => {
    const { buffer } = makeGrid(nb, fill);
    const bs = 1;
    const min = new Vec3(origin[0] * bs, origin[1] * bs, origin[2] * bs);
    return buildSparseOctreeFromBuffer(
        buffer,
        nb[0],
        nb[1],
        nb[2],
        { min, max: new Vec3(min.x + nb[0] * bs, min.y + nb[1] * bs, min.z + nb[2] * bs) },
        { min: new Vec3(0, 0, 0), max: new Vec3(1, 1, 1) },
        0.25
    );
};

describe('voxel lighting file', () => {
    const collision = () => octree([4, 3, 4], (bx, by) => (by === 0 ? FLOOR : null));
    const lighting = (distant) => ({
        octree: octree([3, 2, 5], (bx, by, bz) => (by === 0 ? FLOOR : bx === 1 && bz === 2 ? 'solid' : null), [1, 0, -2]),
        colors: {
            keys: Uint32Array.from([0, 1, 5, 17, 29]),
            colors: Uint8Array.from({ length: 20 }, (_, i) => (i * 37 + 1) & 255)
        },
        distant,
        distantSize: 2
    });
    const distant = Uint8Array.from({ length: 16 }, (_, i) => (i < 4 ? 0 : i * 11));

    it('round-trips the lighting octree, keys, colours and distant map through the pair', async () => {
        const fs = new MemoryFileSystem();
        const light = lighting(distant);
        await writeOctreeFiles(fs, 'scene.voxel.json', collision(), { format: '2', lighting: light });
        const json = decoder.decode(fs.results.get('scene.voxel.json'));
        const meta = JSON.parse(json);
        const lightBin = fs.results.get('scene.voxel.light.bin');
        assert.deepStrictEqual(meta.lighting.originBlock, [1, 0, -2]);
        assert.deepStrictEqual(meta.lighting.blocks, [3, 2, 5]);
        assert.deepStrictEqual(meta.lighting.color, { codec: 'rgbp', count: 5 });
        assert.deepStrictEqual(meta.lighting.distant, { codec: 'rgbp', mapping: 'octahedral', size: 2 });
        assert.strictEqual(meta.lighting.byteLength, lightBin.byteLength);
        // colours start on a 4-byte boundary after the octree
        const treeBytes = meta.lighting.numMixedLeaves * 8 + meta.lighting.numInteriorNodes * 2;
        assert.deepStrictEqual([...lightBin.subarray((treeBytes + 3) & ~3, ((treeBytes + 3) & ~3) + 20)], [
            ...light.colors.colors
        ]);

        const data = readVoxel(json, fs.results.get('scene.voxel.bin'), lightBin);
        assert.deepStrictEqual(data.lighting.keys, light.colors.keys);
        assert.deepStrictEqual(data.lighting.colors, light.colors.colors);
        assert.deepStrictEqual(data.lighting.distant, { size: 2, data: distant });
        assert.deepStrictEqual(data.lighting.nodes, light.octree.nodes);
        assert.deepStrictEqual(data.lighting.leafData, light.octree.leafData);

        // lighting is optional to read
        assert.strictEqual(readVoxel(json, fs.results.get('scene.voxel.bin')).lighting, undefined);
        assert.throws(() => readVoxel(json, fs.results.get('scene.voxel.bin'), lightBin.subarray(1)), /light\.bin/);
    });

    it('writes no distant map section when there is none', async () => {
        const fs = new MemoryFileSystem();
        await writeOctreeFiles(fs, 'a.voxel.json', collision(), { format: '2', lighting: lighting(null) });
        const meta = JSON.parse(decoder.decode(fs.results.get('a.voxel.json')));
        assert.strictEqual(meta.lighting.distant, null);
        const data = readVoxel(meta, fs.results.get('a.voxel.bin'), fs.results.get('a.voxel.light.bin'));
        assert.strictEqual(data.lighting.distant, null);
        assert.strictEqual(data.lighting.keys.length, 5);
    });

    it('adds the lighting entry to the bundle', async () => {
        const fs = new MemoryFileSystem();
        const light = lighting(distant);
        await writeOctreeFiles(fs, 'scene.voxel', collision(), { lighting: light });
        const rfs = new MemoryReadFileSystem();
        rfs.set('s.voxel', fs.results.get('scene.voxel'));
        const zip = new ZipReadFileSystem(await rfs.createSource('s.voxel'));
        const read = async (name) => {
            const stream = (await zip.createSource(name)).read();
            const bytes = await stream.readAll();
            stream.close();
            return bytes;
        };
        const data = readVoxel(
            decoder.decode(await read('scene.voxel.json')),
            await read('scene.voxel.bin'),
            await read('scene.voxel.light.bin')
        );
        assert.deepStrictEqual(data.lighting.keys, light.colors.keys);
    });

    it('writes no lighting without lighting data', async () => {
        const fs = new MemoryFileSystem();
        await writeOctreeFiles(fs, 'a.voxel.json', collision(), { format: '2' });
        assert.ok(!fs.results.has('a.voxel.light.bin'));
        assert.strictEqual(JSON.parse(decoder.decode(fs.results.get('a.voxel.json'))).lighting, undefined);
    });
});

describe('encodeRGBP', () => {
    it('matches the engine encoder and round-trips through decodeRGBP', () => {
        const out = new Uint8Array(4);
        for (const [r, g, b] of [
            [0, 0, 0],
            [0.01, 0.2, 0.9],
            [1, 1, 1],
            [3, 1.5, 0.2],
            [40, 2, 0]
        ]) {
            encodeRGBP(r, g, b, out, 0);
            const got = decodeRGBP(...out);
            [r, g, b].forEach((v, k) => {
                assert.ok(Math.abs(got[k] - v) <= 0.01 * Math.max(1, v), `${[r, g, b]} channel ${k}: ${got[k]}`);
            });
        }
        encodeRGBP(0, 0, 0, out, 0);
        assert.deepStrictEqual([...out], [0, 0, 0, 255], 'black is never the all-zero uncovered texel');
        encodeRGBP(100, 100, 100, out, 0);
        assert.deepStrictEqual([...out], [255, 255, 255, 0], 'clamps at 64');
    });
});

describe('octahedral mapping', () => {
    it('inverts, and puts the upper hemisphere in the inner diamond', () => {
        const d = new Vec3();
        for (let j = 0; j < 16; j++) {
            for (let i = 0; i < 16; i++) {
                const u = (i + 0.5) / 16,
                    v = (j + 0.5) / 16;
                octDecode(u, v, d);
                assert.ok(Math.abs(d.length() - 1) < 1e-6);
                assert.strictEqual(d.y >= 0, Math.abs(2 * u - 1) + Math.abs(2 * v - 1) <= 1);
                const [eu, ev] = octEncode(d.x, d.y, d.z);
                assert.ok(Math.abs(eu - u) < 1e-6 && Math.abs(ev - v) < 1e-6, `texel ${i},${j}`);
            }
        }
        octDecode(0.5, 0.5, d);
        assert.ok(d.y > 0.999, 'centre is straight up');
        octDecode(1, 0.5, d);
        assert.ok(d.x > 0.999, 'right edge middle is +x');
    });
});

describe('faceMasks', () => {
    it('matches a brute-force exposed-face test per direction, across block boundaries', () => {
        let seed = 7;
        const r = () => (seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296;
        const nb = [3, 3, 3];
        const { grid } = makeGrid(nb, () => {
            const p = r();
            if (p < 0.3) return 'solid';
            if (p < 0.8) return [(r() * 0x100000000) >>> 0, (r() * 0x100000000) >>> 0];
            return null;
        });
        const occ = gridOccupancy(grid);
        const solid = (x, y, z) =>
            x >= 0 && y >= 0 && z >= 0 && x < 12 && y < 12 && z < 12 && grid.getVoxel(x, y, z) === 1;
        const out = new Uint32Array(12),
            tmp = new Uint32Array(2);
        const dirs = [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1]
        ];
        for (let bz = 0; bz < 3; bz++)
            for (let by = 0; by < 3; by++)
                for (let bx = 0; bx < 3; bx++) {
                    faceMasks(occ, bx, by, bz, out, tmp);
                    for (let d = 0; d < 6; d++) {
                        const [dx, dy, dz] = dirs[d];
                        for (let bit = 0; bit < 64; bit++) {
                            const x = bx * 4 + (bit & 3),
                                y = by * 4 + ((bit >> 2) & 3),
                                z = bz * 4 + (bit >> 4);
                            const want = solid(x, y, z) && !solid(x + dx, y + dy, z + dz);
                            const word = out[d * 2 + (bit >> 5)];
                            const got = ((word >>> (bit & 31)) & 1) === 1;
                            assert.strictEqual(got, want, `block ${bx},${by},${bz} dir ${d} bit ${bit}`);
                        }
                    }
                }
    });
});

describe('colourFinalGrid', () => {
    const colourAt = (out, key) => {
        const i = [...out.keys].indexOf(key);
        return decodeRGBP(...out.colors.subarray(i * 4, i * 4 + 4));
    };

    it('colours measured blocks and infers unmeasured ones from their neighbours', () => {
        // a 4x2x1 row: floor blocks along y = 0, solid blocks above at x = 0..1
        const nb = [4, 2, 1];
        const { grid } = makeGrid(nb, (bx, by) => (by === 0 ? FLOOR : bx < 2 ? 'solid' : null));
        // in the measured grid (offset by (1, 0, 0)): floor x = 0 and x = 1 measured, the rest not
        const measuredNb = [6, 2, 1];
        const keys = Float64Array.from([1 + 0, 2 + 0]);
        const rgb = Float32Array.from([1, 0, 0, 0, 0, 1]);
        const out = colourFinalGrid(gridOccupancy(grid), { keys, rgb }, measuredNb, [1, 0, 0]);

        // every block a ray can hit is coloured
        assert.deepStrictEqual([...out.keys], [0, 1, 2, 3, 4, 5]);
        assert.strictEqual(out.colors.length, 6 * 4);
        assert.ok(colourAt(out, 0)[0] > 0.95 && colourAt(out, 0)[2] < 0.01, 'measured red');
        assert.ok(colourAt(out, 1)[2] > 0.95 && colourAt(out, 1)[0] < 0.01, 'measured blue');
        // x = 2 floor touches only the blue block, and x = 3 takes its colour a round later
        assert.ok(colourAt(out, 2)[2] > 0.95 && colourAt(out, 2)[0] < 0.01, 'inferred from its coloured neighbour');
        assert.ok(colourAt(out, 3)[2] > 0.95, 'inferred two blocks away');
        // the solid block above x = 0 touches both measured blocks: their mean
        assert.ok(colourAt(out, 4)[0] > 0.2 && colourAt(out, 4)[2] > 0.2, 'mean of coloured neighbours');
    });

    it('skips buried solid blocks; outside the grid is empty', () => {
        const nb = [3, 3, 3];
        const { grid } = makeGrid(nb, () => 'solid');
        const measured = { keys: new Float64Array(0), rgb: new Float32Array(0) };
        const out = colourFinalGrid(gridOccupancy(grid), measured, nb, [0, 0, 0]);
        assert.strictEqual(out.keys.length, 26, 'all but the centre block touch the open outside');
        // nothing measured anywhere: the mean fallback
        assert.ok(colourAt(out, 0).every((v) => Math.abs(v - 0.5) < 0.02));
    });

    it('reads a buffer through a crop offset', () => {
        // a lighting grid viewing blocks 1..2 of a 4x1x1 measured row
        const { buffer } = makeGrid([4, 1, 1], () => FLOOR);
        const lookup = buildBlockLookup(buffer);
        const measured = { keys: Float64Array.from([1, 2]), rgb: Float32Array.from([0, 1, 0, 0, 0, 1]) };
        const out = colourFinalGrid(bufferOccupancy(buffer, lookup, [4, 1, 1], [2, 1, 1], [1, 0, 0]), measured, [4, 1, 1], [
            1, 0, 0
        ]);
        assert.deepStrictEqual([...out.keys], [0, 1]);
        assert.ok(colourAt(out, 0)[1] > 0.95, 'green from measured block 1');
        assert.ok(colourAt(out, 1)[2] > 0.95, 'blue from measured block 2');
    });
});
