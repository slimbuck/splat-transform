/**
 * The splatLighting action: bent normals and AO traced through an object's own opacity, carried
 * through transforms and stored by SOG as one blind texture.
 */

import assert from 'node:assert';
import { dirname, join } from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

import { Vec3 } from 'playcanvas';

import { createChunkDataPool } from '../src/lib/chunk/index.js';
import { dataTableToChunkSource, materializeToDataTable } from '../src/lib/compat/data-table.js';
import { readFile as readRawFile } from '../src/lib/io/read/index.js';
import {
    Column, DataTable, MemoryFileSystem, MemoryReadFileSystem, processDataTable, processSource,
    SPLAT_LIGHTING_COLUMNS, Transform, WebPCodec, ZipReadFileSystem
} from '../src/lib/index.js';
import { bakeTransform } from '../src/lib/ops/index.js';
import { readSogSource } from '../src/lib/readers/read-sog.js';
import { writeSogSource } from '../src/lib/writers/write-sog.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
WebPCodec.wasmUrl = join(__dirname, '..', 'lib', 'webp.wasm');

// Closed spheres of flat, opaque gaussians lying in the surface: count per sphere on a Fibonacci
// spiral, their thin axis along the radius
const spheres = (centres, radius, count) => {
    const n = centres.length * count;
    const cols = Object.fromEntries(
        ['x', 'y', 'z', 'rot_0', 'rot_1', 'rot_2', 'rot_3', 'scale_0', 'scale_1', 'scale_2', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity']
            .map((name) => [name, new Float32Array(n)])
    );
    let i = 0;
    for (const [cx, cy, cz] of centres) {
        for (let k = 0; k < count; k++, i++) {
            const dz = 1 - (2 * (k + 0.5)) / count;
            const r = Math.sqrt(1 - dz * dz);
            const phi = k * 2.399963;
            const dx = r * Math.cos(phi), dy = r * Math.sin(phi);
            cols.x[i] = cx + radius * dx;
            cols.y[i] = cy + radius * dy;
            cols.z[i] = cz + radius * dz;
            // the rotation taking +z to the radius
            let q = [1 + dz, -dy, dx, 0];
            if (q[0] < 1e-6) q = [0, 1, 0, 0];
            const l = Math.hypot(...q);
            [cols.rot_0[i], cols.rot_1[i], cols.rot_2[i], cols.rot_3[i]] = q.map((v) => v / l);
            cols.scale_0[i] = cols.scale_1[i] = Math.log(radius * 0.05);
            cols.scale_2[i] = Math.log(radius * 0.002);
            cols.opacity[i] = 4;
        }
    }
    return new DataTable(Object.entries(cols).map(([name, data]) => new Column(name, data)));
};

// Every gaussian's identity-space position and lighting columns
const readLit = async (src, pool) => {
    const table = await materializeToDataTable(bakeTransform(src, Transform.IDENTITY), pool);
    const col = (name) => table.getColumnByName(name).data;
    return { x: col('x'), y: col('y'), z: col('z'), nx: col('light_nx'), ny: col('light_ny'), nz: col('light_nz'), ao: col('light_ao') };
};

// Mean of normal · (unit direction from centre) over the gaussians
const meanOutward = (lit, [cx, cy, cz] = [0, 0, 0]) => {
    let sum = 0;
    for (let i = 0; i < lit.x.length; i++) {
        const dx = lit.x[i] - cx, dy = lit.y[i] - cy, dz = lit.z[i] - cz;
        const l = Math.hypot(dx, dy, dz);
        sum += (lit.nx[i] * dx + lit.ny[i] * dy + lit.nz[i] * dz) / l;
    }
    return sum / lit.x.length;
};

describe('splatLighting', () => {
    it('points the bent normals of a sphere outward, mostly open', async () => {
        const pool = createChunkDataPool();
        const src = await processSource(dataTableToChunkSource(spheres([[0, 0, 0]], 1, 60000)), [{ kind: 'splatLighting' }], pool);
        assert.deepStrictEqual(src.meta.extraColumns.map((c) => c.name), [...SPLAT_LIGHTING_COLUMNS]);
        const lit = await readLit(src, pool);
        assert.ok(meanOutward(lit) > 0.95, `outward ${meanOutward(lit)}`);
        const meanAo = lit.ao.reduce((a, b) => a + b, 0) / lit.ao.length;
        assert.ok(meanAo > 0.75, `mean AO ${meanAo}`);
    });

    it('darkens where two spheres touch', async () => {
        const pool = createChunkDataPool();
        const src = await processSource(dataTableToChunkSource(spheres([[-1, 0, 0], [1, 0, 0]], 1, 30000)), [{ kind: 'splatLighting' }], pool);
        const lit = await readLit(src, pool);
        // on the left sphere: facing the contact (+x) and facing away (-x)
        const near = [], far = [];
        for (let i = 0; i < lit.x.length; i++) {
            if (lit.x[i] >= 0) continue;
            const radial = lit.x[i] + 1;
            if (radial > 0.95) near.push(lit.ao[i]);
            else if (radial < -0.95) far.push(lit.ao[i]);
        }
        const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
        assert.ok(mean(near) < mean(far) - 0.2, `near ${mean(near)}, far ${mean(far)}`);
    });

    it('turns the normals with a rotation after it', async () => {
        const pool = createChunkDataPool();
        // a sphere off the origin, so the rotation moves it as well as turning it
        const src = await processSource(
            dataTableToChunkSource(spheres([[2, 0, 0]], 1, 30000)),
            [{ kind: 'splatLighting' }, { kind: 'rotate', value: new Vec3(0, 0, 90) }],
            pool
        );
        const lit = await readLit(src, pool);
        assert.ok(meanOutward(lit, [0, 2, 0]) > 0.95, `outward ${meanOutward(lit, [0, 2, 0])}`);
    });

    it('replaces its columns when run again', async () => {
        const pool = createChunkDataPool();
        const src = await processSource(
            dataTableToChunkSource(spheres([[0, 0, 0]], 1, 20000)),
            [{ kind: 'splatLighting' }, { kind: 'splatLighting' }],
            pool
        );
        assert.deepStrictEqual(src.meta.extraColumns.map((c) => c.name), [...SPLAT_LIGHTING_COLUMNS]);
        assert.ok(meanOutward(await readLit(src, pool)) > 0.95);
    });

    it('runs on a DataTable', async () => {
        const table = await processDataTable(spheres([[0, 0, 0]], 1, 20000), [{ kind: 'splatLighting' }]);
        for (const name of SPLAT_LIGHTING_COLUMNS) assert.ok(table.hasColumn(name), name);
        const pool = createChunkDataPool();
        assert.ok(meanOutward(await readLit(dataTableToChunkSource(table), pool)) > 0.95);
    });

    it('is stored by SOG as one unorm8 blind texture', async () => {
        const pool = createChunkDataPool();
        const src = await processSource(dataTableToChunkSource(spheres([[0, 0, 0]], 1, 20000)), [{ kind: 'splatLighting' }], pool);
        const fs = new MemoryFileSystem();
        await writeSogSource(src, pool, { filename: 'out.sog', bundle: true, iterations: 3, logging: 'silent' }, fs);
        const rfs = new MemoryReadFileSystem();
        rfs.set('out.sog', fs.results.get('out.sog'));
        const zip = new ZipReadFileSystem(await rfs.createSource('out.sog'));
        const meta = JSON.parse(new TextDecoder().decode(await readRawFile(zip, 'meta.json')));
        assert.deepStrictEqual(meta.blind, [{
            files: ['blind_0.webp'],
            fields: [
                { name: 'light_nx', type: 'unorm8', range: [-1, 1] },
                { name: 'light_ny', type: 'unorm8', range: [-1, 1] },
                { name: 'light_nz', type: 'unorm8', range: [-1, 1] },
                { name: 'light_ao', type: 'unorm8' }
            ]
        }]);
        const sog = await readSogSource(zip, 'meta.json', pool);
        assert.ok(meanOutward(await readLit(sog, pool)) > 0.94);
        await sog.close();
    });
});
