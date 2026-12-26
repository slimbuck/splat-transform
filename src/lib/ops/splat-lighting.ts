import { DIRECTION_COLUMNS, otherLayout } from '../chunk';
import type { ChunkDataPool, ChunkSource, ChunkSourceMetadata, ExtraColumn, ReadRequest } from '../chunk';
import { Transform } from '../utils';

import { bakeTransform } from './bake-transform';

/**
 * The extra columns {@link splatLightingSource} adds: each gaussian's bent normal (`light_nx`,
 * `light_ny`, `light_nz`, unit length, in the file's stored space as its rotation is) and its
 * ambient occlusion (`light_ao`, 0 enclosed to 1 open). A renderer lighting the gaussian scales the
 * directional part of the light it receives along the bent normal by the AO, leaving its average,
 * since captured colours already hold the capture's own occlusion.
 */
const SPLAT_LIGHTING_COLUMNS: readonly string[] = [...DIRECTION_COLUMNS[0], 'light_ao'];

/** Per-gaussian lighting data, one value per gaussian in each array. */
type SplatLightingData = {
    /** Bent normal, xyz interleaved (unit length). */
    normal: Float32Array;
    /** Ambient occlusion, 0 to 1. */
    ao: Float32Array;
};

// neighbour-centroid grid: cells across the largest extent
const CENTROID_CELLS = 24;
// occlusion grid: cells across the largest extent, plus padding cells each side
const OCCLUSION_CELLS = 128;
const PAD = 2;
// rays start this many occlusion cells out along the normal and march this far (of the extent)
const RAY_OFFSET = 2.5;
const RAY_REACH = 0.3;
// rays per gaussian: a few each way to orient the normal, then the bent normal and AO
const ORIENT_RAYS = 8;
const AO_RAYS = 32;

// cosine-weighted directions about +z, on a golden-angle spiral
const hemisphere = (n: number): Float32Array => {
    const dirs = new Float32Array(n * 3);
    for (let k = 0; k < n; k++) {
        const u = (k + 0.5) / n;
        const phi = k * 2.399963;
        const r = Math.sqrt(u);
        dirs[k * 3] = r * Math.cos(phi);
        dirs[k * 3 + 1] = r * Math.sin(phi);
        dirs[k * 3 + 2] = Math.sqrt(1 - u);
    }
    return dirs;
};

/**
 * Each gaussian's bent normal and ambient occlusion, from its own object alone (so they hold
 * wherever the object moves). The normal is the gaussian's thinnest axis, pointed away from the
 * centroid of its neighbours, then toward whichever side sees more of the outside, then smoothed
 * over the gaussians around it. The occlusion is traced through a grid of the object's opacity
 * (128 cells across its largest extent, the inside filled solid): rays over the normal's
 * hemisphere give the AO (the mean transmittance) and the bent normal (the transmittance-weighted
 * mean direction).
 *
 * Meant for one object (a person, a prop), not a scene: the grid spans the object's bounds.
 *
 * @param count - Number of gaussians.
 * @param positions - Positions, xyz interleaved.
 * @param rotations - Rotation quaternions, wxyz interleaved.
 * @param scales - Log scales, xyz interleaved.
 * @param opacities - Linear opacities (may exceed 1).
 * @returns The bent normals and AO.
 */
const computeSplatLighting = (
    count: number,
    positions: Float32Array,
    rotations: Float32Array,
    scales: Float32Array,
    opacities: Float32Array
): SplatLightingData => {
    const normal = new Float32Array(count * 3);
    const ao = new Float32Array(count).fill(1);
    if (count === 0) return { normal, ao };

    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < count; i++) {
        for (let a = 0; a < 3; a++) {
            const v = positions[i * 3 + a];
            if (v < min[a]) min[a] = v;
            if (v > max[a]) max[a] = v;
        }
    }
    const extent = Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2]);
    if (!Number.isFinite(extent)) {
        throw new Error('splatLighting: positions must be finite (filter NaN and Inf first)');
    }
    const mid = [0, 1, 2].map((a) => (min[a] + max[a]) / 2);

    // raw normals: the thinnest axis, rotated into place
    const nrm = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
        const s = i * 3;
        let a = 0;
        if (scales[s + 1] < scales[s + a]) a = 1;
        if (scales[s + 2] < scales[s + a]) a = 2;
        const q = i * 4;
        let qw = rotations[q],
            qx = rotations[q + 1],
            qy = rotations[q + 2],
            qz = rotations[q + 3];
        const ql = Math.hypot(qw, qx, qy, qz) || 1;
        qw /= ql;
        qx /= ql;
        qy /= ql;
        qz /= ql;
        const vx = a === 0 ? 1 : 0,
            vy = a === 1 ? 1 : 0,
            vz = a === 2 ? 1 : 0;
        // v' = v + 2w(q x v) + 2 q x (q x v)
        const tx = 2 * (qy * vz - qz * vy),
            ty = 2 * (qz * vx - qx * vz),
            tz = 2 * (qx * vy - qy * vx);
        nrm[s] = vx + qw * tx + (qy * tz - qz * ty);
        nrm[s + 1] = vy + qw * ty + (qz * tx - qx * tz);
        nrm[s + 2] = vz + qw * tz + (qx * ty - qy * tx);
    }

    // a point (or a single gaussian) has no shape to trace: its raw normal, fully open
    if (!(extent > 0)) {
        normal.set(nrm);
        return { normal, ao };
    }

    // away from the centroid of the neighbours (the 27 coarse cells around), else from the middle
    {
        const cell = extent / CENTROID_CELLS;
        const dims = [0, 1, 2].map((a) => Math.floor((max[a] - min[a]) / cell) + 3);
        const sums = new Float64Array(dims[0] * dims[1] * dims[2] * 4);
        const cellOf = new Int32Array(count);
        for (let i = 0; i < count; i++) {
            const s = i * 3;
            const c =
                Math.floor((positions[s] - min[0]) / cell) +
                1 +
                dims[0] *
                    (Math.floor((positions[s + 1] - min[1]) / cell) +
                        1 +
                        dims[1] * (Math.floor((positions[s + 2] - min[2]) / cell) + 1));
            cellOf[i] = c;
            sums[c * 4] += positions[s];
            sums[c * 4 + 1] += positions[s + 1];
            sums[c * 4 + 2] += positions[s + 2];
            sums[c * 4 + 3]++;
        }
        const sy = dims[0],
            sz = dims[0] * dims[1];
        for (let i = 0; i < count; i++) {
            const s = i * 3;
            let cx = 0,
                cy = 0,
                cz = 0,
                cn = 0;
            for (let dz = -1; dz <= 1; dz++) {
                for (let dy = -1; dy <= 1; dy++) {
                    for (let dx = -1; dx <= 1; dx++) {
                        const h = (cellOf[i] + dx + dy * sy + dz * sz) * 4;
                        cx += sums[h];
                        cy += sums[h + 1];
                        cz += sums[h + 2];
                        cn += sums[h + 3];
                    }
                }
            }
            const px = positions[s],
                py = positions[s + 1],
                pz = positions[s + 2];
            let ox = px - cx / cn,
                oy = py - cy / cn,
                oz = pz - cz / cn;
            if (Math.hypot(ox, oy, oz) < cell * 0.05) {
                ox = px - mid[0];
                oy = py - mid[1];
                oz = pz - mid[2];
            }
            if (nrm[s] * ox + nrm[s + 1] * oy + nrm[s + 2] * oz < 0) {
                nrm[s] = -nrm[s];
                nrm[s + 1] = -nrm[s + 1];
                nrm[s + 2] = -nrm[s + 2];
            }
        }
    }

    // occlusion grid: opacity per cell
    const fc = extent / OCCLUSION_CELLS;
    const gn = [0, 1, 2].map((a) => Math.ceil((max[a] - min[a]) / fc) + 1 + 2 * PAD);
    const NC = gn[0] * gn[1] * gn[2];
    const sy1 = gn[0],
        sz1 = gn[0] * gn[1];
    const cellOf = new Int32Array(count);
    const alpha = new Float32Array(count);
    const occ = new Float32Array(NC);
    for (let i = 0; i < count; i++) {
        const s = i * 3;
        const g =
            Math.floor((positions[s] - min[0]) / fc) +
            PAD +
            sy1 * (Math.floor((positions[s + 1] - min[1]) / fc) + PAD) +
            sz1 * (Math.floor((positions[s + 2] - min[2]) / fc) + PAD);
        cellOf[i] = g;
        alpha[i] = Math.max(0, Math.min(1, opacities[i]));
        occ[g] += alpha[i];
    }
    for (let g = 0; g < NC; g++) occ[g] = 1 - Math.exp(-occ[g]);

    // the inside filled solid (gaussians mostly cover the skin): cells above half opacity, dilated
    // a cell to close gaps, flood-filled from outside; whatever the flood can't reach is inside
    const wall = new Uint8Array(NC);
    for (let z = 1; z < gn[2] - 1; z++) {
        for (let y = 1; y < gn[1] - 1; y++) {
            for (let x = 1; x < gn[0] - 1; x++) {
                const g = x + sy1 * y + sz1 * z;
                if (occ[g] < 0.5) continue;
                for (let dz = -1; dz <= 1; dz++) {
                    for (let dy = -1; dy <= 1; dy++) {
                        for (let dx = -1; dx <= 1; dx++) wall[g + dx + dy * sy1 + dz * sz1] = 1;
                    }
                }
            }
        }
    }
    const outside = new Uint8Array(NC);
    const stack = new Int32Array(NC);
    let top = 0;
    const visit = (h: number) => {
        if (outside[h] || wall[h]) return;
        outside[h] = 1;
        stack[top++] = h;
    };
    visit(0);
    while (top > 0) {
        const g = stack[--top];
        const x = g % gn[0],
            y = Math.floor(g / sy1) % gn[1],
            z = Math.floor(g / sz1);
        if (x > 0) visit(g - 1);
        if (x < gn[0] - 1) visit(g + 1);
        if (y > 0) visit(g - sy1);
        if (y < gn[1] - 1) visit(g + sy1);
        if (z > 0) visit(g - sz1);
        if (z < gn[2] - 1) visit(g + sz1);
    }
    for (let g = 0; g < NC; g++) if (!outside[g] && !wall[g]) occ[g] = 1;

    // rays over a normal's hemisphere from gaussian i: out = [mean transmittance, weighted dir xyz]
    const reach = Math.ceil((RAY_REACH * extent) / fc);
    const out = new Float64Array(4);
    const cast = (i: number, nx: number, ny: number, nz: number, dirs: Float32Array) => {
        const s = i * 3;
        const ax = Math.abs(nx) < 0.9 ? 1 : 0,
            ay = ax ? 0 : 1;
        // tangent = (ax, ay, 0) x n, bitangent = n x tangent
        let tx = ay * nz,
            ty = -ax * nz,
            tz = ax * ny - ay * nx;
        const tl = Math.hypot(tx, ty, tz);
        tx /= tl;
        ty /= tl;
        tz /= tl;
        const bx = ny * tz - nz * ty,
            by = nz * tx - nx * tz,
            bz = nx * ty - ny * tx;
        const ox = (positions[s] - min[0]) / fc + PAD + RAY_OFFSET * nx;
        const oy = (positions[s + 1] - min[1]) / fc + PAD + RAY_OFFSET * ny;
        const oz = (positions[s + 2] - min[2]) / fc + PAD + RAY_OFFSET * nz;
        let vs = 0,
            ex = 0,
            ey = 0,
            ez = 0;
        const n = dirs.length / 3;
        for (let k = 0; k < n; k++) {
            const hx = dirs[k * 3],
                hy = dirs[k * 3 + 1],
                hz = dirs[k * 3 + 2];
            const dx = tx * hx + bx * hy + nx * hz,
                dy = ty * hx + by * hy + ny * hz,
                dz = tz * hx + bz * hy + nz * hz;
            let T = 1;
            for (let st = 0; st < reach && T > 0.02; st++) {
                const cx = Math.floor(ox + dx * st),
                    cy = Math.floor(oy + dy * st),
                    cz = Math.floor(oz + dz * st);
                if (cx < 0 || cy < 0 || cz < 0 || cx >= gn[0] || cy >= gn[1] || cz >= gn[2]) break;
                T *= 1 - occ[cx + sy1 * cy + sz1 * cz];
            }
            vs += T;
            ex += T * dx;
            ey += T * dy;
            ez += T * dz;
        }
        out[0] = vs / n;
        out[1] = ex;
        out[2] = ey;
        out[3] = ez;
    };

    // orientation: keep whichever side of the normal sees more of the outside
    const few = hemisphere(ORIENT_RAYS);
    for (let i = 0; i < count; i++) {
        const s = i * 3;
        const nx = nrm[s],
            ny = nrm[s + 1],
            nz = nrm[s + 2];
        cast(i, nx, ny, nz, few);
        const front = out[0];
        cast(i, -nx, -ny, -nz, few);
        if (out[0] > front + 0.05) {
            nrm[s] = -nx;
            nrm[s + 1] = -ny;
            nrm[s + 2] = -nz;
        }
    }

    // smoothing: the opacity-weighted mean normal over the 3x3x3 cells around each gaussian, kept
    // raw where opposite sides cancel (thin parts) or the mean disagrees with it
    const nsum = new Float32Array(NC * 3);
    for (let i = 0; i < count; i++) {
        const g = cellOf[i] * 3,
            s = i * 3,
            al = alpha[i];
        nsum[g] += nrm[s] * al;
        nsum[g + 1] += nrm[s + 1] * al;
        nsum[g + 2] += nrm[s + 2] * al;
    }
    const smooth = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
        const s = i * 3;
        let x = 0,
            y = 0,
            z = 0;
        for (let dz = -1; dz <= 1; dz++) {
            for (let dy = -1; dy <= 1; dy++) {
                for (let dx = -1; dx <= 1; dx++) {
                    const h = (cellOf[i] + dx + dy * sy1 + dz * sz1) * 3;
                    x += nsum[h];
                    y += nsum[h + 1];
                    z += nsum[h + 2];
                }
            }
        }
        const L = Math.hypot(x, y, z);
        if (L > 1e-6 && (x * nrm[s] + y * nrm[s + 1] + z * nrm[s + 2]) / L > 0.2) {
            smooth[s] = x / L;
            smooth[s + 1] = y / L;
            smooth[s + 2] = z / L;
        } else {
            smooth[s] = nrm[s];
            smooth[s + 1] = nrm[s + 1];
            smooth[s + 2] = nrm[s + 2];
        }
    }

    // bent normal and AO over the smoothed normal's hemisphere
    const dirs = hemisphere(AO_RAYS);
    for (let i = 0; i < count; i++) {
        const s = i * 3;
        const nx = smooth[s],
            ny = smooth[s + 1],
            nz = smooth[s + 2];
        cast(i, nx, ny, nz, dirs);
        ao[i] = out[0];
        const el = Math.hypot(out[1], out[2], out[3]);
        if (el > 1e-6) {
            normal[s] = out[1] / el;
            normal[s + 1] = out[2] / el;
            normal[s + 2] = out[3] / el;
        } else {
            normal[s] = nx;
            normal[s + 1] = ny;
            normal[s + 2] = nz;
        }
    }

    return { normal, ao };
};

/**
 * A view of `src` with extra float columns appended (or replacing same-named ones), their values
 * resident, one per gaussian.
 *
 * @param src - A single-LOD source.
 * @param columns - The new columns and their values.
 * @param pool - Pool for the parent's `other` layer temporaries.
 * @returns The view.
 */
const withColumns = (
    src: ChunkSource,
    columns: { column: ExtraColumn; values: Float32Array }[],
    pool: ChunkDataPool
): ChunkSource => {
    const names = new Set(columns.map((c) => c.column.name));
    const kept = src.meta.extraColumns.filter((c) => !names.has(c.name));
    const extraColumns = [...kept, ...columns.map((c) => c.column)];
    const layout = otherLayout(extraColumns);
    const parentLayout = src.meta.layouts.other;
    // word offsets of the kept columns, in the parent's record and in ours
    const keptFrom = kept.map((c) => parentLayout!.fields[c.name].byteOffset >>> 2);
    const keptTo = kept.map((c) => layout.fields[c.name].byteOffset >>> 2);
    const newTo = columns.map((c) => layout.fields[c.column.name].byteOffset >>> 2);
    const meta: ChunkSourceMetadata = {
        ...src.meta,
        extraColumns,
        availableLayers: new Set([...src.meta.availableLayers, 'other']),
        layouts: { ...src.meta.layouts, other: layout }
    };
    const stride = layout.stride >>> 2;
    const parentStride = parentLayout ? parentLayout.stride >>> 2 : 0;
    const chunkSize = src.meta.chunkSize;

    const read = async (request: ReadRequest): Promise<void> => {
        const dst = request.other;
        if (!dst) {
            await src.read(request);
            return;
        }
        const count = dst.count;
        const tmp = kept.length ? pool.acquire('other', parentLayout!, count) : null;
        try {
            await src.read({ ...request, other: tmp ?? undefined });
            const out = new Uint32Array(dst.data);
            if (tmp) {
                const from = new Uint32Array(tmp.data);
                for (let i = 0; i < count; i++) {
                    for (let k = 0; k < kept.length; k++)
                        out[i * stride + keptTo[k]] = from[i * parentStride + keptFrom[k]];
                }
            }
            const outF = new Float32Array(dst.data);
            const gather = 'indices' in request;
            const base = gather ? 0 : request.chunkIndex * chunkSize;
            for (let i = 0; i < count; i++) {
                const row = gather ? request.indices[request.indexOffset + i] : base + i;
                for (let k = 0; k < columns.length; k++) outF[i * stride + newTo[k]] = columns[k].values[row];
            }
        } finally {
            tmp?.release();
        }
    };

    return { meta, read, close: () => src.close() };
};

/**
 * Adds each gaussian's bent normal and ambient occlusion to a source, as the extra columns
 * {@link SPLAT_LIGHTING_COLUMNS} (replacing any already there), computed by
 * {@link computeSplatLighting} over one object. The source's pending transform is baked first
 * into the stored space every writer uses, so the normals are in the space of the rotations
 * written beside them; transforms after this turn the normals with the gaussians.
 *
 * The columns are tagged as one SOG blind texture (unorm8 each, the normal over [-1, 1]), so a
 * SOG write stores them in 4 bytes a gaussian without being asked; a PLY write stores them as
 * float properties.
 *
 * @param source - A single-LOD source holding one object.
 * @param pool - Pool for the read pass and the view's temporaries.
 * @returns The source with the lighting columns, in the writers' stored space.
 */
const splatLightingSource = async (source: ChunkSource, pool: ChunkDataPool): Promise<ChunkSource> => {
    if (source.meta.numLods > 1) {
        throw new Error('splatLighting: light one LOD at a time — select a single LOD first');
    }
    const src = bakeTransform(source, Transform.PLY);
    const n = src.meta.numGaussians;
    const positions = new Float32Array(n * 3);
    const rotations = new Float32Array(n * 4);
    const scales = new Float32Array(n * 3);
    const opacities = new Float32Array(n);
    const positionLayout = src.meta.layouts.position!;
    const geometricLayout = src.meta.layouts.geometric!;
    let base = 0;
    for (let k = 0; k < (src.meta.numChunks[0] ?? 0); k++) {
        const count = Math.min(src.meta.chunkSize, n - base);
        const position = pool.acquire('position', positionLayout, count);
        const geometric = pool.acquire('geometric', geometricLayout, count);
        try {
            await src.read({ chunkIndex: k, position, geometric });
            positions.set(new Float32Array(position.data, 0, count * 3), base * 3);
            const g = new Float32Array(geometric.data, 0, count * 8);
            for (let i = 0; i < count; i++) {
                const o = i * 8,
                    r = (base + i) * 4,
                    s = (base + i) * 3;
                rotations[r] = g[o];
                rotations[r + 1] = g[o + 1];
                rotations[r + 2] = g[o + 2];
                rotations[r + 3] = g[o + 3];
                scales[s] = g[o + 4];
                scales[s + 1] = g[o + 5];
                scales[s + 2] = g[o + 6];
                opacities[base + i] = g[o + 7];
            }
        } finally {
            position.release();
            geometric.release();
        }
        base += count;
    }

    const { normal, ao } = computeSplatLighting(n, positions, rotations, scales, opacities);
    const axis = (a: number) => {
        const values = new Float32Array(n);
        for (let i = 0; i < n; i++) values[i] = normal[i * 3 + a];
        return values;
    };

    // one blind texture of its own, after any the source already stores
    const texture = Math.max(-1, ...src.meta.extraColumns.map((c) => c.sogBlind?.texture ?? -1)) + 1;
    const unit = { texture, encoding: 'unorm8', range: [-1, 1] } as const;
    const [nx, ny, nz, aoName] = SPLAT_LIGHTING_COLUMNS;
    return withColumns(
        src,
        [
            { column: { name: nx, type: 'float32', sogBlind: unit }, values: axis(0) },
            { column: { name: ny, type: 'float32', sogBlind: unit }, values: axis(1) },
            { column: { name: nz, type: 'float32', sogBlind: unit }, values: axis(2) },
            { column: { name: aoName, type: 'float32', sogBlind: { texture, encoding: 'unorm8' } }, values: ao }
        ],
        pool
    );
};

export { SPLAT_LIGHTING_COLUMNS, computeSplatLighting, splatLightingSource };
export type { SplatLightingData };
