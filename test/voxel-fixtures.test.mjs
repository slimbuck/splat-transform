/**
 * Conformance: decode every spec/voxel fixture with readVoxel and check isSolid for every voxel
 * in its grid against the expected solid set (computed from the fixture's definition).
 */

import { readdirSync, readFileSync } from 'node:fs';
import { describe, it } from 'node:test';
import assert from 'node:assert';

import { MemoryReadFileSystem, ZipReadFileSystem, readVoxel } from '../src/lib/index.js';

const dir = new URL('../spec/voxel/fixtures/', import.meta.url);
const SOLID = 0xff000000;

// isSolid for a grid-local voxel, following spec/voxel/voxel-format.md
const isSolid = (data, x, y, z) => {
    const [nbx, nby, nbz] = data.blocks;
    if (x < 0 || y < 0 || z < 0 || x >= nbx * 4 || y >= nby * 4 || z >= nbz * 4) {
        return data.outside === 'solid';
    }
    if (data.nodes.length === 0) return false;
    const bx = x >> 2, by = y >> 2, bz = z >> 2;
    let node = data.nodes[0];
    for (let level = data.treeDepth - 1; level >= 0 && node !== SOLID; level--) {
        const childMask = node >>> 24;
        const octant = (((bz >> level) & 1) << 2) | (((by >> level) & 1) << 1) | ((bx >> level) & 1);
        if (!(childMask & (1 << octant))) return false;
        let rank = 0;
        for (let o = 0; o < octant; o++) if (childMask & (1 << o)) rank++;
        node = data.nodes[(node & 0xffffff) + rank];
    }
    if (node === SOLID) return true;
    const bit = (z & 3) * 16 + (y & 3) * 4 + (x & 3);
    const word = data.leafData[node * 2 + (bit >> 5)];
    return ((word >>> (bit & 31)) & 1) === 1;
};

const load = async (expected) => {
    const bundle = expected.files.find(f => f.endsWith('.voxel'));
    if (bundle) {
        const rfs = new MemoryReadFileSystem();
        rfs.set(bundle, new Uint8Array(readFileSync(new URL(bundle, dir))));
        const zip = new ZipReadFileSystem(await rfs.createSource(bundle));
        const read = async (name) => {
            const stream = (await zip.createSource(name)).read();
            const bytes = await stream.readAll();
            stream.close();
            return bytes;
        };
        const base = bundle.slice(0, -'.voxel'.length);
        return readVoxel(new TextDecoder().decode(await read(`${base}.voxel.json`)), await read(`${base}.voxel.bin`));
    }
    const json = expected.files.find(f => f.endsWith('.voxel.json'));
    const bin = expected.files.find(f => f.endsWith('.voxel.bin') && !f.endsWith('.light.bin'));
    const light = expected.files.find(f => f.endsWith('.voxel.light.bin'));
    return readVoxel(
        readFileSync(new URL(json, dir), 'utf8'),
        new Uint8Array(readFileSync(new URL(bin, dir))),
        light ? new Uint8Array(readFileSync(new URL(light, dir))) : undefined
    );
};

// RGBP to linear, as the engine's decodeRGBP
const decodeRGBP = (r, g, b, p) => [r, g, b].map(c => ((c / 255) * (8 - (7 * p) / 255)) ** 2);

// every voxel of a grid and one beyond each face against the expected solid list
const checkSolid = (data, blocks, solidVoxels, outside) => {
    const solid = new Set(solidVoxels.map(v => v.join(',')));
    const [nx, ny, nz] = blocks.map(b => b * 4);
    for (let z = -1; z <= nz; z++) {
        for (let y = -1; y <= ny; y++) {
            for (let x = -1; x <= nx; x++) {
                const inside = x >= 0 && y >= 0 && z >= 0 && x < nx && y < ny && z < nz;
                const want = inside ? solid.has(`${x},${y},${z}`) : outside === 'solid';
                assert.strictEqual(isSolid(data, x, y, z), want, `voxel ${x},${y},${z}`);
            }
        }
    }
};

describe('voxel format fixtures', () => {
    const names = readdirSync(dir).filter(f => f.endsWith('.expected.json'));

    it('has fixtures', () => {
        assert.ok(names.length >= 8);
    });

    for (const name of names) {
        it(name.replace('.expected.json', ''), async () => {
            const expected = JSON.parse(readFileSync(new URL(name, dir), 'utf8'));
            const data = await load(expected);
            assert.strictEqual(data.version, expected.version);
            assert.strictEqual(data.voxelSize, expected.voxelSize);
            assert.deepStrictEqual(data.originBlock, expected.originBlock);
            assert.deepStrictEqual(data.blocks, expected.blocks);
            assert.strictEqual(data.outside, expected.outside);

            checkSolid(data, expected.blocks, expected.solidVoxels, expected.outside);

            if (!expected.lighting) {
                assert.strictEqual(data.lighting, undefined);
                return;
            }
            const want = expected.lighting;
            const light = data.lighting;
            assert.deepStrictEqual(light.originBlock, want.originBlock);
            assert.deepStrictEqual(light.blocks, want.blocks);
            checkSolid({ ...light, outside: 'empty' }, want.blocks, want.solidVoxels, 'empty');

            const [nbx, nby] = want.blocks;
            assert.strictEqual(light.keys.length, want.colors.length);
            for (const c of want.colors) {
                const [bx, by, bz] = c.block;
                const i = light.keys.indexOf(bx + nbx * (by + nby * bz));
                assert.ok(i >= 0, `block ${c.block} has a colour`);
                const got = [...light.colors.subarray(i * 4, i * 4 + 4)];
                assert.deepStrictEqual(got, c.rgbp);
                decodeRGBP(...got).forEach((v, k) => {
                    assert.ok(Math.abs(v - c.linear[k]) <= 0.02 * Math.max(1, c.linear[k]), `block ${c.block} channel ${k}`);
                });
            }

            assert.strictEqual(light.distant.size, want.distant.size);
            for (const t of want.distant.texels) {
                const o = (t.j * want.distant.size + t.i) * 4;
                const got = [...light.distant.data.subarray(o, o + 4)];
                assert.deepStrictEqual(got, t.rgbp);
                assert.strictEqual(got.some(b => b !== 0), t.covered);
            }
        });
    }
});
