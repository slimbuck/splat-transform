/**
 * Voxel format v2: encode/decode round trips against the octree builder, readVoxel for v1.1 and
 * v2, metadata validation, and the 4-byte aligned .voxel bundle.
 */

import { describe, it } from 'node:test';
import assert from 'node:assert';

import { Vec3 } from 'playcanvas';

import { MemoryFileSystem, MemoryReadFileSystem, ZipFileSystem, ZipReadFileSystem, readVoxel } from '../src/lib/index.js';
import { BlockMaskBuffer } from '../src/lib/voxel/block-mask-buffer.js';
import { buildSparseOctreeFromBuffer, SOLID_LEAF_MARKER } from '../src/lib/writers/sparse-octree.js';
import { writeOctreeFiles } from '../src/lib/writers/write-voxel.js';

const decoder = new TextDecoder();

// deterministic PRNG
const rng = (seed) => () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

/**
 * Build an octree over an nbx×nby×nbz block grid at `origin` (in blocks). `fill(bx, by, bz)`
 * returns null (empty), 'solid', or [lo, hi] for a mixed block.
 */
const buildOctree = (nbx, nby, nbz, fill, origin = [0, 0, 0], voxelResolution = 0.25) => {
    const buffer = new BlockMaskBuffer();
    for (let bz = 0; bz < nbz; bz++) {
        for (let by = 0; by < nby; by++) {
            for (let bx = 0; bx < nbx; bx++) {
                const v = fill(bx, by, bz);
                if (!v) continue;
                const idx = bx + nbx * (by + nby * bz);
                if (v === 'solid') buffer.addBlock(idx, 0xffffffff, 0xffffffff);
                else buffer.addBlock(idx, v[0] >>> 0, v[1] >>> 0);
            }
        }
    }
    const bs = 4 * voxelResolution;
    const gridBounds = {
        min: new Vec3(origin[0] * bs, origin[1] * bs, origin[2] * bs),
        max: new Vec3((origin[0] + nbx) * bs, (origin[1] + nby) * bs, (origin[2] + nbz) * bs)
    };
    const sceneBounds = { min: new Vec3(-1, -2, -3), max: new Vec3(4, 5, 6) };
    return buildSparseOctreeFromBuffer(buffer, nbx, nby, nbz, gridBounds, sceneBounds, voxelResolution);
};

const writePair = async (octree, info) => {
    const fs = new MemoryFileSystem();
    await writeOctreeFiles(fs, 'scene.voxel.json', octree, info);
    return {
        json: decoder.decode(fs.results.get('scene.voxel.json')),
        bin: fs.results.get('scene.voxel.bin')
    };
};

const randomScene = (seed, nbx, nby, nbz) => {
    const r = rng(seed);
    // a solid slab (collapses to solid interior nodes), scattered solids and mixed blocks
    return buildOctree(nbx, nby, nbz, (bx, by, bz) => {
        if (by < 4) return 'solid';
        const p = r();
        if (p < 0.08) return 'solid';
        if (p < 0.3) return [(r() * 0x100000000) | 1, r() * 0x100000000];
        return null;
    }, [-7, 3, -2]);
};

describe('voxel v2', () => {
    it('round-trips octrees bit-exactly', async () => {
        for (const [seed, nbx, nby, nbz] of [[1, 9, 7, 5], [2, 32, 16, 24], [3, 33, 8, 17], [4, 1, 1, 1]]) {
            const octree = randomScene(seed, nbx, nby, nbz);
            const { json, bin } = await writePair(octree, { format: '2' });
            const meta = JSON.parse(json);
            assert.strictEqual(meta.version, '2.0');
            assert.strictEqual(meta.binByteLength, bin.byteLength);
            assert.strictEqual(meta.numMixedLeaves, octree.numMixedLeaves);
            assert.strictEqual(meta.numInteriorNodes, octree.numInteriorNodes);
            assert.strictEqual(bin.byteLength, octree.numMixedLeaves * 8 + octree.numInteriorNodes * 2);

            const data = readVoxel(json, bin);
            assert.deepStrictEqual(data.nodes, octree.nodes, `nodes differ (seed ${seed})`);
            assert.deepStrictEqual(data.leafData, octree.leafData, `leafData differ (seed ${seed})`);
            assert.strictEqual(data.treeDepth, octree.treeDepth);
            assert.deepStrictEqual(data.originBlock, [-7, 3, -2]);
            assert.deepStrictEqual(data.blocks, [nbx, nby, nbz]);
        }
    });

    it('stores the leaf masks first so they are 4-byte aligned in the binary', async () => {
        const octree = randomScene(5, 16, 8, 16);
        const { bin } = await writePair(octree, { format: '2' });
        const masks = new Uint32Array(bin.buffer, bin.byteOffset, octree.numMixedLeaves * 2);
        assert.deepStrictEqual(masks, octree.leafData);
    });

    it('handles empty and solid roots', async () => {
        const empty = buildOctree(4, 4, 4, () => null);
        const e = await writePair(empty, { format: '2' });
        assert.strictEqual(JSON.parse(e.json).root, 'empty');
        assert.strictEqual(e.bin.byteLength, 0);
        assert.strictEqual(readVoxel(e.json, e.bin).nodes.length, 0);

        const solid = buildOctree(4, 4, 4, () => 'solid');
        const s = await writePair(solid, { format: '2' });
        const meta = JSON.parse(s.json);
        assert.strictEqual(meta.root, 'solid');
        assert.strictEqual(s.bin.byteLength, 0);
        assert.deepStrictEqual(readVoxel(s.json, s.bin).nodes, new Uint32Array([SOLID_LEAF_MARKER]));
    });

    it('writes the integer grid, frame, outside and generation metadata', async () => {
        const octree = randomScene(6, 8, 8, 8);
        const generation = {
            opacityCutoff: 0.1,
            exteriorFill: { radius: 1.6 },
            floorFill: null,
            carve: { height: 1.6, radius: 0.2 },
            seed: [1, 2, 3]
        };
        const { json, bin } = await writePair(octree, { format: '2', outside: 'solid', generation, sourceCount: 1234 });
        const meta = JSON.parse(json);
        assert.strictEqual(meta.frame, 'playcanvas');
        assert.strictEqual(meta.outside, 'solid');
        assert.strictEqual(meta.voxelSize, 0.25);
        assert.deepStrictEqual(meta.originBlock, [-7, 3, -2]);
        assert.deepStrictEqual(meta.blocks, [8, 8, 8]);
        assert.deepStrictEqual(meta.generation, generation);
        assert.strictEqual(meta.source.count, 1234);
        assert.deepStrictEqual(meta.source.bounds, { min: [-1, -2, -3], max: [4, 5, 6] });
        for (const gone of ['gridBounds', 'treeDepth', 'leafSize', 'voxelResolution', 'nodeCount', 'leafDataCount']) {
            assert.ok(!(gone in meta), `${gone} should not be in v2 metadata`);
        }
        assert.strictEqual(readVoxel(json, bin).outside, 'solid');
        const plain = await writePair(octree, { format: '2' });
        assert.strictEqual(readVoxel(plain.json, plain.bin).outside, 'empty');
    });

    it('reads v1.1 pairs into the same arrays and grid', async () => {
        const octree = randomScene(7, 12, 10, 9);
        const v1 = await writePair(octree);
        assert.strictEqual(JSON.parse(v1.json).version, '1.1');
        const data = readVoxel(v1.json, v1.bin);
        assert.deepStrictEqual(data.nodes, octree.nodes);
        assert.deepStrictEqual(data.leafData, octree.leafData);
        assert.deepStrictEqual(data.originBlock, [-7, 3, -2]);
        assert.deepStrictEqual(data.blocks, [12, 10, 9]);
        assert.strictEqual(data.outside, 'empty');
    });

    it('rejects mismatched pairs, unknown versions and frames, and corrupt topology', async () => {
        const octree = randomScene(8, 8, 8, 8);
        const { json, bin } = await writePair(octree, { format: '2' });
        const meta = JSON.parse(json);

        assert.throws(() => readVoxel(json, bin.subarray(0, bin.byteLength - 2)), /different exports/);
        assert.throws(() => readVoxel({ ...meta, version: '3.0' }, bin), /unsupported/);
        assert.throws(() => readVoxel({ ...meta, version: '1.0' }, bin), /unsupported/);
        assert.throws(() => readVoxel({ ...meta, version: 2 }, bin), /invalid version/);
        assert.throws(() => readVoxel({ ...meta, frame: 'ply' }, bin), /unknown frame/);

        // a solid bit outside the child mask
        const bad = bin.slice();
        const topo = meta.numMixedLeaves * 8;
        bad[topo + 1] = (~bad[topo] & 0xff) | bad[topo + 1];
        if (bad[topo] !== 0xff) assert.throws(() => readVoxel(json, bad), /invalid masks/);

        // a minor version bump with extra fields still reads
        assert.strictEqual(readVoxel({ ...meta, version: '2.7', future: { x: 1 } }, bin).nodes.length, octree.nodes.length);
    });

    it('rejects a v1.1 .voxel bundle', async () => {
        const octree = randomScene(9, 4, 4, 4);
        await assert.rejects(writeOctreeFiles(new MemoryFileSystem(), 'scene.voxel', octree, { format: '1.1' }), /v2 only/);
    });
});

// local header data offsets of every entry, from the central directory
const entryDataOffsets = (bytes) => {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const eocd = bytes.length - 22;
    const count = view.getUint16(eocd + 10, true);
    let p = view.getUint32(eocd + 16, true);
    const out = {};
    for (let i = 0; i < count; i++) {
        const nameLen = view.getUint16(p + 28, true);
        const extraLen = view.getUint16(p + 30, true);
        const commentLen = view.getUint16(p + 32, true);
        const method = view.getUint16(p + 10, true);
        const local = view.getUint32(p + 42, true);
        const name = decoder.decode(bytes.subarray(p + 46, p + 46 + nameLen));
        const lNameLen = view.getUint16(local + 26, true);
        const lExtraLen = view.getUint16(local + 28, true);
        out[name] = { offset: local + 30 + lNameLen + lExtraLen, method };
        p += 46 + nameLen + extraLen + commentLen;
    }
    return out;
};

describe('voxel bundle', () => {
    it('writes a stored zip with 4-byte aligned entries that reads back', async () => {
        const octree = randomScene(10, 20, 12, 16);
        const fs = new MemoryFileSystem();
        await writeOctreeFiles(fs, 'out/church.voxel', octree);
        const bytes = fs.results.get('out/church.voxel');
        assert.ok(bytes);

        const entries = entryDataOffsets(bytes);
        assert.deepStrictEqual(Object.keys(entries), ['church.voxel.json', 'church.voxel.bin']);
        for (const e of Object.values(entries)) {
            assert.strictEqual(e.method, 0);
            assert.strictEqual(e.offset % 4, 0);
        }

        const rfs = new MemoryReadFileSystem();
        rfs.set('b.voxel', bytes);
        const zip = new ZipReadFileSystem(await rfs.createSource('b.voxel'));
        const read = async (name) => {
            const stream = (await zip.createSource(name)).read();
            const data = await stream.readAll();
            stream.close();
            return data;
        };
        const json = decoder.decode(await read('church.voxel.json'));
        assert.strictEqual(JSON.parse(json).version, '2.0');

        // view the bin in place in the archive buffer, as an aligned reader would
        const binOffset = entries['church.voxel.bin'].offset;
        const inPlace = bytes.subarray(binOffset, binOffset + JSON.parse(json).binByteLength);
        const data = readVoxel(json, inPlace);
        assert.strictEqual(data.leafData.buffer, bytes.buffer, 'leafData should be a view, not a copy');
        assert.deepStrictEqual(data.nodes, octree.nodes);
        assert.deepStrictEqual(data.leafData, octree.leafData);
        assert.deepStrictEqual(await read('church.voxel.bin'), inPlace);
    });

    it('aligns entries for any name length', async () => {
        for (let len = 1; len <= 12; len++) {
            const memFs = new MemoryFileSystem();
            const zipFs = new ZipFileSystem(await memFs.createWriter('a.zip'), { align: 4 });
            for (const name of ['x'.repeat(len), `${'y'.repeat(len + 3)}.bin`, 'z']) {
                const w = await zipFs.createWriter(name);
                await w.write(new Uint8Array(len * 7 + 1));
                await w.close();
            }
            await zipFs.close();
            for (const e of Object.values(entryDataOffsets(memFs.results.get('a.zip')))) {
                assert.strictEqual(e.offset % 4, 0, `name length ${len}`);
            }
        }
    });
});
