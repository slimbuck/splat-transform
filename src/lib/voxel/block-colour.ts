import type { ChunkData, ChunkDataPool, ChunkSource } from '../chunk';
import { SH_REST_COUNTS } from '../chunk';
import type { Bounds } from '../data-table';
import { GAUSSIAN_COLOUR_SCALE, GpuBlockColour, SEE_BINS } from '../gpu';
import type { BatchSpec, BlockColourResult, GpuVoxelization } from '../gpu';
import type { GaussianBVH } from '../spatial';
import { logger } from '../utils';

import { ABSENT, BlockIndexMap, SOLID } from './block-index-map';
import type { BlockMaskBuffer } from './block-mask-buffer';
import { BLOCK_MIXED, BLOCK_SOLID, readBlockType } from './sparse-voxel-grid';
import type { SparseVoxelGrid } from './sparse-voxel-grid';
import { buildBlockLookup } from './voxel-query';
import type { BlockLookup } from './voxel-query';

// ---------------------------------------------------------------------------
// Block occupancy views
// ---------------------------------------------------------------------------

/**
 * Read access to a block grid: 0 empty, 1 solid, 2 mixed (with its mask).
 *
 * @ignore
 */
type BlockOccupancy = {
    nbx: number;
    nby: number;
    nbz: number;
    /** Block type at a block coordinate; out of range is empty. */
    type(bx: number, by: number, bz: number): number;
    /** Solid fraction of a block: 0, 1, or popcount / 64 for a mixed block. */
    fraction(bx: number, by: number, bz: number): number;
    /** Mask of a non-empty block (all ones when solid) into `out`. */
    mask(bx: number, by: number, bz: number, out: Uint32Array): void;
    /** Visit every non-empty block. */
    forEachNonEmpty(cb: (bx: number, by: number, bz: number, type: number) => void): void;
};

const popcount32 = (v: number): number => {
    v -= (v >>> 1) & 0x55555555;
    v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
    return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
};

/**
 * Occupancy over a voxelization buffer, optionally viewed through a crop: block (0, 0, 0) of
 * the view is block `offset` of the buffer's grid.
 *
 * @param buffer - Voxelization buffer.
 * @param lookup - Block lookup built from the buffer.
 * @param sourceNb - Block counts the buffer's indices are linearized with.
 * @param nb - Block counts of the view.
 * @param offset - Buffer block coordinate of the view's origin.
 * @returns The occupancy view.
 * @ignore
 */
const bufferOccupancy = (
    buffer: BlockMaskBuffer,
    lookup: BlockLookup,
    sourceNb: [number, number, number],
    nb: [number, number, number] = sourceNb,
    offset: [number, number, number] = [0, 0, 0]
): BlockOccupancy => {
    const [snx, sny] = sourceNb;
    const [nbx, nby, nbz] = nb;
    const state = (bx: number, by: number, bz: number): number => {
        if (bx < 0 || by < 0 || bz < 0 || bx >= nbx || by >= nby || bz >= nbz) return ABSENT;
        return lookup.blocks.get(bx + offset[0] + snx * (by + offset[1] + sny * (bz + offset[2])));
    };
    return {
        nbx,
        nby,
        nbz,
        type(bx, by, bz) {
            const s = state(bx, by, bz);
            return s === ABSENT ? 0 : s === SOLID ? BLOCK_SOLID : BLOCK_MIXED;
        },
        fraction(bx, by, bz) {
            const s = state(bx, by, bz);
            if (s === ABSENT) return 0;
            if (s === SOLID) return 1;
            return (popcount32(lookup.masks[s * 2]) + popcount32(lookup.masks[s * 2 + 1])) / 64;
        },
        mask(bx, by, bz, out) {
            const s = state(bx, by, bz);
            if (s === SOLID) {
                out[0] = out[1] = 0xffffffff;
            } else if (s >= 0) {
                out[0] = lookup.masks[s * 2];
                out[1] = lookup.masks[s * 2 + 1];
            } else {
                out[0] = out[1] = 0;
            }
        },
        forEachNonEmpty(cb) {
            const visit = (indices: Float64Array, type: number) => {
                for (let i = 0; i < indices.length; i++) {
                    const idx = indices[i];
                    const bx = (idx % snx) - offset[0];
                    const by = (Math.floor(idx / snx) % sny) - offset[1];
                    const bz = Math.floor(idx / (snx * sny)) - offset[2];
                    if (bx < 0 || by < 0 || bz < 0 || bx >= nbx || by >= nby || bz >= nbz) continue;
                    cb(bx, by, bz, type);
                }
            };
            visit(buffer.getSolidBlocks(), BLOCK_SOLID);
            visit(buffer.getMixedBlocks().blockIdx, BLOCK_MIXED);
        }
    };
};

/**
 * Occupancy over a voxel grid.
 *
 * @param grid - The grid.
 * @returns The occupancy view.
 * @ignore
 */
const gridOccupancy = (grid: SparseVoxelGrid): BlockOccupancy => {
    const { nbx, nby, nbz, bStride, types, masks } = grid;
    const type = (bx: number, by: number, bz: number): number => {
        if (bx < 0 || by < 0 || bz < 0 || bx >= nbx || by >= nby || bz >= nbz) return 0;
        return readBlockType(types, bx + by * nbx + bz * bStride);
    };
    return {
        nbx,
        nby,
        nbz,
        type,
        fraction(bx, by, bz) {
            const t = type(bx, by, bz);
            if (t !== BLOCK_MIXED) return t === BLOCK_SOLID ? 1 : 0;
            const s = masks.slot(bx + by * nbx + bz * bStride);
            return (popcount32(masks.lo[s]) + popcount32(masks.hi[s])) / 64;
        },
        mask(bx, by, bz, out) {
            const t = type(bx, by, bz);
            if (t === BLOCK_MIXED) {
                const s = masks.slot(bx + by * nbx + bz * bStride);
                out[0] = masks.lo[s];
                out[1] = masks.hi[s];
            } else {
                out[0] = out[1] = t === BLOCK_SOLID ? 0xffffffff : 0;
            }
        },
        forEachNonEmpty(cb) {
            for (let w = 0; w < types.length; w++) {
                const word = types[w];
                if (word === 0) continue;
                for (let lane = 0; lane < 16; lane++) {
                    const t = (word >>> (lane * 2)) & 3;
                    if (t === 0) continue;
                    const idx = w * 16 + lane;
                    const bz = Math.floor(idx / bStride);
                    const rem = idx - bz * bStride;
                    const by = Math.floor(rem / nbx);
                    cb(rem - by * nbx, by, bz, t);
                }
            }
        }
    };
};

/**
 * Whether a solid block has a face neighbour that isn't solid (so a ray can hit it).
 *
 * @param occ - Occupancy view.
 * @param bx - Block x.
 * @param by - Block y.
 * @param bz - Block z.
 * @param outsideSolid - Whether out-of-grid neighbours count as solid.
 * @returns True when exposed.
 */
const isExposed = (occ: BlockOccupancy, bx: number, by: number, bz: number, outsideSolid: boolean): boolean => {
    const n = (x: number, y: number, z: number) => {
        if (x < 0 || y < 0 || z < 0 || x >= occ.nbx || y >= occ.nby || z >= occ.nbz) return !outsideSolid;
        return occ.type(x, y, z) !== BLOCK_SOLID;
    };
    return (
        n(bx - 1, by, bz) ||
        n(bx + 1, by, bz) ||
        n(bx, by - 1, bz) ||
        n(bx, by + 1, bz) ||
        n(bx, by, bz - 1) ||
        n(bx, by, bz + 1)
    );
};

/**
 * Exposed faces of a block's solid voxels, per direction: for each of +x, -x, +y, -y, +z, -z, the
 * solid voxels whose neighbour that way is empty, looking across block boundaries (out of the
 * grid counts as empty).
 *
 * @param occ - Occupancy view.
 * @param bx - Block x.
 * @param by - Block y.
 * @param bz - Block z.
 * @param out - Receives 12 u32: (lo, hi) per direction.
 * @param tmp - Scratch, two u32.
 * @ignore
 */
const faceMasks = (
    occ: BlockOccupancy,
    bx: number,
    by: number,
    bz: number,
    out: Uint32Array,
    tmp: Uint32Array
): void => {
    // empty voxels of a block as four 16-bit z slices (bit = y * 4 + x)
    const empties = (x: number, y: number, z: number): number[] => {
        occ.mask(x, y, z, tmp);
        const lo = ~tmp[0],
            hi = ~tmp[1];
        return [lo & 0xffff, (lo >>> 16) & 0xffff, hi & 0xffff, (hi >>> 16) & 0xffff];
    };
    occ.mask(bx, by, bz, tmp);
    const s = [tmp[0] & 0xffff, tmp[0] >>> 16, tmp[1] & 0xffff, tmp[1] >>> 16];
    const e = s.map((v) => ~v & 0xffff);
    const px = empties(bx + 1, by, bz),
        nx = empties(bx - 1, by, bz);
    const py = empties(bx, by + 1, bz),
        ny = empties(bx, by - 1, bz);
    const pz = empties(bx, by, bz + 1),
        nz = empties(bx, by, bz - 1);
    const faces = [0, 0, 0, 0, 0, 0].map(() => [0, 0, 0, 0]);
    for (let z = 0; z < 4; z++) {
        const E = e[z];
        const right = ((E >>> 1) & 0x7777) | ((px[z] & 0x1111) << 3);
        const left = ((E << 1) & 0xeeee) | ((nx[z] & 0x8888) >>> 3);
        const up = ((E >>> 4) & 0x0fff) | ((py[z] & 0x000f) << 12);
        const down = ((E << 4) & 0xfff0) | ((ny[z] & 0xf000) >>> 12);
        const front = z < 3 ? e[z + 1] : pz[0];
        const back = z > 0 ? e[z - 1] : nz[3];
        [right, left, up, down, front, back].forEach((v, d) => {
            faces[d][z] = s[z] & v & 0xffff;
        });
    }
    for (let d = 0; d < 6; d++) {
        const f = faces[d];
        out[d * 2] = (f[0] | (f[1] << 16)) >>> 0;
        out[d * 2 + 1] = (f[2] | (f[3] << 16)) >>> 0;
    }
};

// ---------------------------------------------------------------------------
// Per-Gaussian colour bake
// ---------------------------------------------------------------------------

const SH_C0 = 0.28209479177387814;

/**
 * Iterate a source's colour layer chunk by chunk, in the row order `materializeToDataTable`
 * uses (LODs laid out in order).
 *
 * @param source - The source.
 * @param pool - Chunk pool.
 * @param cb - Receives the first row, row count and the chunk's colour floats.
 */
const forEachColorChunk = async (
    source: ChunkSource,
    pool: ChunkDataPool,
    cb: (rowStart: number, count: number, data: Float32Array) => void
): Promise<void> => {
    const { meta } = source;
    let rowStart = 0;
    for (let lod = 0; lod < meta.numLods; lod++) {
        const lodCount = meta.lodCounts[lod];
        const lodChunks = meta.numChunks[lod] ?? 0;
        for (let k = 0; k < lodChunks; k++) {
            const count = Math.min(meta.chunkSize, lodCount - k * meta.chunkSize);
            const color: ChunkData = pool.acquire('color', meta.layouts.color!, count);
            try {
                await source.read({ chunkIndex: k, lod, color });
                cb(rowStart, count, new Float32Array(color.data, 0, count * (color.stride >> 2)));
            } finally {
                color.release();
            }
            rowStart += count;
        }
    }
};

/**
 * Bake one colour per Gaussian: its view-independent (DC) colour and opacity. Colours stay in
 * display (sRGB) space: the colour kernel blends them along each ray, as the splat renderer does,
 * and linearizes per ray.
 *
 * @param source - The splat, for its colour layer.
 * @param pool - Chunk pool.
 * @param n - Number of Gaussians.
 * @param logitOpacity - Opacity logits, used where `linearOpacity` is null.
 * @param linearOpacity - True linear opacity (may exceed 1), when the splat has it.
 * @returns Two u32 per Gaussian: `pack2x16unorm(r, g)` and `pack2x16unorm(b, opacity)`, each / scale.
 * @ignore
 */
const bakeGaussianColours = async (
    source: ChunkSource,
    pool: ChunkDataPool,
    n: number,
    logitOpacity: ArrayLike<number>,
    linearOpacity: ArrayLike<number> | null
): Promise<Uint32Array> => {
    const out = new Uint32Array(n * 2);
    const stride = 3 + SH_REST_COUNTS[source.meta.shBands];
    const unorm = (v: number) => Math.min(65535, Math.max(0, Math.round((v / GAUSSIAN_COLOUR_SCALE) * 65535)));

    const bar = logger.bar('Baking colour', Math.max(1, n));
    await forEachColorChunk(source, pool, (rowStart, count, data) => {
        bar.update(rowStart + count);
        for (let i = 0; i < count; i++) {
            const g = rowStart + i;
            const o = i * stride;
            const r = 0.5 + SH_C0 * data[o];
            const gr = 0.5 + SH_C0 * data[o + 1];
            const b = 0.5 + SH_C0 * data[o + 2];
            const a = linearOpacity ? linearOpacity[g] : 1 / (1 + Math.exp(-logitOpacity[g]));
            out[g * 2] = (unorm(r) | (unorm(gr) << 16)) >>> 0;
            out[g * 2 + 1] = (unorm(b) | (unorm(a) << 16)) >>> 0;
        }
    });
    bar.end();
    return out;
};

// ---------------------------------------------------------------------------
// Per-block accumulation on the GPU
// ---------------------------------------------------------------------------

/**
 * Measured block colours: sorted block keys (linear indices in the measured grid) and their
 * colours in linear light. Blocks that no Gaussian weight reached aren't listed.
 *
 * @ignore
 */
type MeasuredColours = {
    keys: Float64Array;
    rgb: Float32Array;
};

/**
 * Accumulate a colour for every mixed and exposed solid block of the voxelization: what probe rays
 * entering the block's exposed voxel faces see, through the block and up to 0.6 m behind it (see
 * {@link GpuBlockColour}). Blocks that no Gaussian reaches get no colour.
 *
 * @param bvh - Gaussian BVH used for voxelization.
 * @param voxelization - GPU voxelization with the Gaussians uploaded.
 * @param gaussianColours - Baked colours from {@link bakeGaussianColours}.
 * @param occupancy - Occupancy of the voxelization grid.
 * @param gridBounds - Bounds of that grid.
 * @param voxelResolution - Voxel size.
 * @returns The measured colours.
 * @ignore
 */
const accumulateBlockColours = async (
    bvh: GaussianBVH,
    voxelization: GpuVoxelization,
    gaussianColours: Uint32Array,
    occupancy: BlockOccupancy,
    gridBounds: Bounds,
    voxelResolution: number
): Promise<MeasuredColours> => {
    const { nbx, nby, nbz } = occupancy;
    // Small batch regions: every block's workgroup walks all Gaussians overlapping its batch
    // region, so a smaller region means far fewer Gaussians per block. Rays reach SEE_BINS voxels
    // past the block, so the query grows by that margin.
    const B = 4;
    const maskWords = 12;
    const margin = SEE_BINS * voxelResolution;
    const BB = B * B * B;
    const nBX = Math.ceil(nbx / B);
    const nBY = Math.ceil(nby / B);

    // target blocks sorted by batch: batchKey * BB + local index
    let targets = new Float64Array(1 << 16);
    let numTargets = 0;
    occupancy.forEachNonEmpty((bx, by, bz, type) => {
        if (type === BLOCK_SOLID && !isExposed(occupancy, bx, by, bz, false)) return;
        if (numTargets === targets.length) {
            const grown = new Float64Array(targets.length * 2);
            grown.set(targets);
            targets = grown;
        }
        const batchKey = Math.floor(bx / B) + nBX * (Math.floor(by / B) + nBY * Math.floor(bz / B));
        targets[numTargets++] = batchKey * BB + (bx % B) + B * ((by % B) + B * (bz % B));
    });
    targets = targets.subarray(0, numTargets).sort();

    const gpu = new GpuBlockColour(voxelization.graphicsDevice, voxelization, gaussianColours, BB);
    const maxBlocks = BB;
    const blockSize = 4 * voxelResolution;
    const MEGA_MAX_BATCHES = 512;
    const MEGA_MAX_INDICES = 2 * 1024 * 1024;

    const keys = new Float64Array(numTargets);
    const rgb = new Float32Array(numTargets * 3);
    let numMeasured = 0;
    const maskTmp = new Uint32Array(maskWords);
    const maskTmp2 = new Uint32Array(2);

    type Pending = BatchSpec & { bx: number; by: number; bz: number; first: number; last: number };
    const slotIndices = [new Uint32Array(1 << 20), new Uint32Array(1 << 20)];
    let slot = 0;
    let indexOffset = 0;
    let pending: Pending[] = [];
    let masks = new Uint32Array(MEGA_MAX_BATCHES * maxBlocks * maskWords);
    let inflight: { result: Promise<BlockColourResult>; batches: Pending[] } | null = null;

    const collect = (sums: Float32Array, batches: Pending[]) => {
        for (let b = 0; b < batches.length; b++) {
            const batch = batches[b];
            for (let t = batch.first; t < batch.last; t++) {
                const local = targets[t] % BB;
                const lx = local % B,
                    ly = Math.floor(local / B) % B,
                    lz = Math.floor(local / (B * B));
                const flat = lx + batch.numBlocksX * (ly + batch.numBlocksY * lz);
                const s = (b * maxBlocks + flat) * 4;
                const w = sums[s + 3];
                if (!(w > 0)) continue;
                keys[numMeasured] = batch.bx + lx + nbx * (batch.by + ly + nby * (batch.bz + lz));
                rgb[numMeasured * 3] = sums[s] / w;
                rgb[numMeasured * 3 + 1] = sums[s + 1] / w;
                rgb[numMeasured * 3 + 2] = sums[s + 2] / w;
                numMeasured++;
            }
        }
    };

    const flush = async () => {
        if (pending.length === 0) return;
        const result = gpu.submit(slot, slotIndices[slot], indexOffset, pending, masks, voxelResolution);
        if (inflight) {
            collect((await inflight.result).sums, inflight.batches);
        }
        inflight = { result, batches: pending };
        pending = [];
        indexOffset = 0;
        slot = 1 - slot;
        masks = new Uint32Array(MEGA_MAX_BATCHES * maxBlocks * maskWords);
    };

    const bar = logger.bar('Colouring', Math.max(1, numTargets));
    try {
        let t = 0;
        while (t < numTargets) {
            const batchKey = Math.floor(targets[t] / BB);
            let end = t;
            while (end < numTargets && Math.floor(targets[end] / BB) === batchKey) end++;

            const bx = (batchKey % nBX) * B;
            const by = (Math.floor(batchKey / nBX) % nBY) * B;
            const bz = Math.floor(batchKey / (nBX * nBY)) * B;
            const cx = Math.min(B, nbx - bx),
                cy = Math.min(B, nby - by),
                cz = Math.min(B, nbz - bz);
            const minX = gridBounds.min.x + bx * blockSize;
            const minY = gridBounds.min.y + by * blockSize;
            const minZ = gridBounds.min.z + bz * blockSize;

            const query = () =>
                bvh.queryOverlappingRawInto(
                    minX - margin,
                    minY - margin,
                    minZ - margin,
                    minX + cx * blockSize + margin,
                    minY + cy * blockSize + margin,
                    minZ + cz * blockSize + margin,
                    slotIndices[slot],
                    indexOffset
                );
            let count = query();
            if (indexOffset + count > slotIndices[slot].length) {
                const grown = new Uint32Array(Math.max(slotIndices[slot].length * 2, indexOffset + count));
                grown.set(slotIndices[slot].subarray(0, indexOffset));
                slotIndices[slot] = grown;
                count = query();
            }

            if (count > 0) {
                const base = pending.length * maxBlocks * maskWords;
                for (let k = t; k < end; k++) {
                    const local = targets[k] % BB;
                    const lx = local % B,
                        ly = Math.floor(local / B) % B,
                        lz = Math.floor(local / (B * B));
                    // one ray per exposed voxel face
                    faceMasks(occupancy, bx + lx, by + ly, bz + lz, maskTmp, maskTmp2);
                    const flat = lx + cx * (ly + cy * lz);
                    masks.set(maskTmp, base + flat * maskWords);
                }
                pending.push({
                    indexOffset,
                    indexCount: count,
                    blockMin: { x: minX, y: minY, z: minZ },
                    numBlocksX: cx,
                    numBlocksY: cy,
                    numBlocksZ: cz,
                    bx,
                    by,
                    bz,
                    first: t,
                    last: end
                });
                indexOffset += count;
                if (pending.length >= MEGA_MAX_BATCHES || indexOffset >= MEGA_MAX_INDICES) {
                    await flush();
                }
            }
            bar.update(end);
            t = end;
        }
        await flush();
        if (inflight) {
            collect(
                (await (inflight as { result: Promise<BlockColourResult> }).result).sums,
                (inflight as { batches: Pending[] }).batches
            );
        }
    } finally {
        bar.end();
        gpu.destroy();
    }

    // keys come out batch-ordered; sort by key
    const order = new Uint32Array(numMeasured);
    for (let i = 0; i < numMeasured; i++) order[i] = i;
    order.sort((a, b) => keys[a] - keys[b]);
    const sortedKeys = new Float64Array(numMeasured);
    const sortedRgb = new Float32Array(numMeasured * 3);
    for (let i = 0; i < numMeasured; i++) {
        const j = order[i];
        sortedKeys[i] = keys[j];
        sortedRgb[i * 3] = rgb[j * 3];
        sortedRgb[i * 3 + 1] = rgb[j * 3 + 1];
        sortedRgb[i * 3 + 2] = rgb[j * 3 + 2];
    }
    return { keys: sortedKeys, rgb: sortedRgb };
};

// ---------------------------------------------------------------------------
// Final grid colours
// ---------------------------------------------------------------------------

/**
 * Colour data for a written lighting grid: sorted u32 block keys and their RGBP colours.
 *
 * @ignore
 */
type VoxelColors = {
    keys: Uint32Array;
    /** 4 bytes per key, RGBP. */
    colors: Uint8Array;
};

/**
 * Encode linear RGB as PlayCanvas RGBP: gamma 2 colour divided by a shared multiplier in 1..8,
 * stored in alpha as `1 - (multiplier - 1) / 7`. Decodes as `(rgb * (8 - 7 * a))²` (the engine's
 * `decodeRGBP`), so values up to 64 are representable. Unlike the engine's `encodeRGBP`, alpha is
 * rounded down, so the stored multiplier is never below the brightest channel and it doesn't clip.
 *
 * @param r - Linear red.
 * @param g - Linear green.
 * @param b - Linear blue.
 * @param out - Receives 4 bytes.
 * @param o - Offset into `out`.
 * @ignore
 */
const encodeRGBP = (r: number, g: number, b: number, out: Uint8Array, o: number): void => {
    const gr = Math.sqrt(Math.max(0, r));
    const gg = Math.sqrt(Math.max(0, g));
    const gb = Math.sqrt(Math.max(0, b));
    const maxVal = Math.min(8, Math.max(1, gr, gg, gb));
    const v = Math.floor((1 - (maxVal - 1) / 7) * 255) / 255;
    const m = 8 - 7 * v;
    out[o] = Math.min(255, Math.round((gr / m) * 255));
    out[o + 1] = Math.min(255, Math.round((gg / m) * 255));
    out[o + 2] = Math.min(255, Math.round((gb / m) * 255));
    out[o + 3] = Math.round(v * 255);
};

const lowerBound = (arr: Float64Array, key: number): number => {
    let lo = 0,
        hi = arr.length;
    while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (arr[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
};

/**
 * Colour the blocks a ray can hit in a lighting grid: mixed blocks and solid blocks with a
 * non-solid face neighbour (outside the grid is empty). Measured colours are looked up through
 * the offset between the grids. Blocks no Gaussian weight reached take the colour of the nearest
 * coloured block, spreading one block per round over the 26-neighbourhood, and any left after
 * that take the mean colour.
 *
 * @param occ - Occupancy of the lighting grid.
 * @param measured - Measured colours.
 * @param measuredNb - Block counts of the measured grid.
 * @param offset - Measured-grid block coordinate of the lighting grid's origin.
 * @returns Sorted keys and RGBP colours.
 * @ignore
 */
const colourFinalGrid = (
    occ: BlockOccupancy,
    measured: MeasuredColours,
    measuredNb: [number, number, number],
    offset: [number, number, number]
): VoxelColors => {
    const { nbx, nby, nbz } = occ;
    if (nbx * nby * nbz > 0x100000000) {
        throw new Error(`Voxel colour needs u32 block keys, but the grid has ${nbx * nby * nbz} blocks`);
    }

    const bar = logger.bar('Final colour', 1);
    let keys = new Float64Array(1 << 16);
    let n = 0;
    occ.forEachNonEmpty((bx, by, bz, type) => {
        if (type === BLOCK_SOLID && !isExposed(occ, bx, by, bz, false)) return;
        if (n === keys.length) {
            const grown = new Float64Array(keys.length * 2);
            grown.set(keys);
            keys = grown;
        }
        keys[n++] = bx + nbx * (by + nby * bz);
    });
    keys = keys.subarray(0, n).sort();

    const [mnx, mny, mnz] = measuredNb;
    const rgb = new Float32Array(n * 3);
    const has = new Uint8Array(n);
    let numHas = 0;
    let sum0 = 0,
        sum1 = 0,
        sum2 = 0;
    for (let i = 0; i < n; i++) {
        const k = keys[i];
        const mx = (k % nbx) + offset[0],
            my = (Math.floor(k / nbx) % nby) + offset[1],
            mz = Math.floor(k / (nbx * nby)) + offset[2];
        if (mx < 0 || my < 0 || mz < 0 || mx >= mnx || my >= mny || mz >= mnz) continue;
        const mk = mx + mnx * (my + mny * mz);
        const j = lowerBound(measured.keys, mk);
        if (j < measured.keys.length && measured.keys[j] === mk) {
            rgb[i * 3] = measured.rgb[j * 3];
            rgb[i * 3 + 1] = measured.rgb[j * 3 + 1];
            rgb[i * 3 + 2] = measured.rgb[j * 3 + 2];
            sum0 += rgb[i * 3];
            sum1 += rgb[i * 3 + 1];
            sum2 += rgb[i * 3 + 2];
            numHas++;
            has[i] = 1;
        }
    }

    if (numHas < n) {
        const index = new BlockIndexMap(n);
        for (let i = 0; i < n; i++) index.set(keys[i], i);
        let todo: number[] = [];
        for (let i = 0; i < n; i++) if (!has[i]) todo.push(i);
        const MAX_ROUNDS = 64;
        for (let round = 0; round < MAX_ROUNDS && todo.length; round++) {
            const filled: number[] = [];
            const next: number[] = [];
            for (const i of todo) {
                const k = keys[i];
                const bx = k % nbx,
                    by = Math.floor(k / nbx) % nby,
                    bz = Math.floor(k / (nbx * nby));
                let c0 = 0,
                    c1 = 0,
                    c2 = 0,
                    cn = 0;
                for (let dz = -1; dz <= 1; dz++) {
                    for (let dy = -1; dy <= 1; dy++) {
                        for (let dx = -1; dx <= 1; dx++) {
                            const x = bx + dx,
                                y = by + dy,
                                z = bz + dz;
                            if (x < 0 || y < 0 || z < 0 || x >= nbx || y >= nby || z >= nbz) continue;
                            const j = index.get(x + nbx * (y + nby * z));
                            if (j < 0 || has[j] !== 1) continue;
                            c0 += rgb[j * 3];
                            c1 += rgb[j * 3 + 1];
                            c2 += rgb[j * 3 + 2];
                            cn++;
                        }
                    }
                }
                if (cn > 0) {
                    rgb[i * 3] = c0 / cn;
                    rgb[i * 3 + 1] = c1 / cn;
                    rgb[i * 3 + 2] = c2 / cn;
                    filled.push(i);
                } else {
                    next.push(i);
                }
            }
            // mark after the round so colour spreads one block per round
            for (const i of filled) has[i] = 1;
            if (filled.length === 0) break;
            todo = next;
        }
        const mean = numHas > 0 ? [sum0 / numHas, sum1 / numHas, sum2 / numHas] : [0.5, 0.5, 0.5];
        for (const i of todo) {
            rgb[i * 3] = mean[0];
            rgb[i * 3 + 1] = mean[1];
            rgb[i * 3 + 2] = mean[2];
        }
        logger.info(`colour: ${numHas} measured, ${n - numHas - todo.length} inferred, ${todo.length} mean`);
    }

    bar.end();
    const outKeys = new Uint32Array(n);
    const colors = new Uint8Array(n * 4);
    for (let i = 0; i < n; i++) {
        outKeys[i] = keys[i];
        encodeRGBP(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], colors, i * 4);
    }
    return { keys: outKeys, colors };
};

/**
 * Build the voxelization occupancy and bake + accumulate measured block colours, while the BVH
 * and GPU Gaussians from voxelization are still alive.
 *
 * @param options - Inputs.
 * @param options.source - The splat, for its colour layer.
 * @param options.pool - Chunk pool.
 * @param options.numGaussians - Number of Gaussians (rows of the source).
 * @param options.logitOpacity - Opacity logits, used where `linearOpacity` is null.
 * @param options.linearOpacity - True linear opacity (may exceed 1), when the splat has it.
 * @param options.bvh - Gaussian BVH.
 * @param options.voxelization - GPU voxelization with the Gaussians uploaded.
 * @param options.buffer - Filtered voxelization buffer.
 * @param options.nb - Its block counts.
 * @param options.gridBounds - Its bounds.
 * @param options.voxelResolution - Voxel size.
 * @returns Measured colours keyed in the voxelization grid.
 * @ignore
 */
const measureBlockColours = async (options: {
    source: ChunkSource;
    pool: ChunkDataPool;
    numGaussians: number;
    logitOpacity: ArrayLike<number>;
    linearOpacity: ArrayLike<number> | null;
    bvh: GaussianBVH;
    voxelization: GpuVoxelization;
    buffer: BlockMaskBuffer;
    nb: [number, number, number];
    gridBounds: Bounds;
    voxelResolution: number;
}): Promise<MeasuredColours> => {
    const { buffer, nb, gridBounds, voxelResolution } = options;
    const lookup = buildBlockLookup(buffer);

    const occupancy = bufferOccupancy(buffer, lookup, nb);
    const baked = await bakeGaussianColours(
        options.source,
        options.pool,
        options.numGaussians,
        options.logitOpacity,
        options.linearOpacity
    );
    const measured = await accumulateBlockColours(
        options.bvh,
        options.voxelization,
        baked,
        occupancy,
        gridBounds,
        voxelResolution
    );
    lookup.blocks.releaseStorage();
    return measured;
};

export {
    measureBlockColours,
    faceMasks,
    colourFinalGrid,
    encodeRGBP,
    bufferOccupancy,
    gridOccupancy,
    type VoxelColors,
    type MeasuredColours,
    type BlockOccupancy
};
