import { basename } from 'pathe';
import { Vec3 } from 'playcanvas';

import {
    Column,
    DataTable,
    computeGaussianExtents,
    computeWriteTransform,
    transformColumns,
    withOpacityLogit
} from '../data-table';
import type { Bounds } from '../data-table';
import { GpuDilation, GpuVoxelization } from '../gpu';
import { writeFile, ZipFileSystem } from '../io/write';
import type { FileSystem } from '../io/write';
import { voxelTreeDepth } from '../readers/read-voxel';
import type { VoxelGeneration, VoxelMetadataV2, VoxelOutside, VoxelRoot } from '../readers/read-voxel';
import { GaussianBVH } from '../spatial';
import type { CollisionMeshShape, DeviceCreator } from '../types';
import { fmtCount, logger, Transform } from '../utils';
import { version } from '../version';
import { filterAndFillBlocks, alignGridBounds, carve, fillExterior, fillFloor, voxelizeToBuffer } from '../voxel';
import type { NavSeed } from '../voxel';
import type { BlockMaskBuffer } from '../voxel/block-mask-buffer';
import { SparseVoxelGrid } from '../voxel/sparse-voxel-grid';

import { buildCollisionMesh } from './collision-glb';
import {
    buildSparseOctree,
    buildSparseOctreeFromBuffer,
    MAX_V1_MIXED_LEAVES,
    SOLID_LEAF_MARKER
} from './sparse-octree';
import type { SparseOctree } from './sparse-octree';
import { logWrittenFile } from './utils';

const MAX_MUTABLE_GRID_PEAK_BYTES = 1024 * 1024 * 1024;

type OccupiedBlockBounds = {
    minBx: number;
    minBy: number;
    minBz: number;
    maxBx: number;
    maxBy: number;
    maxBz: number;
};

const getBufferOccupiedBounds = (
    buffer: BlockMaskBuffer,
    nbx: number,
    nby: number,
    nbz: number
): OccupiedBlockBounds | null => {
    let minBx = nbx,
        minBy = nby,
        minBz = nbz;
    let maxBx = -1,
        maxBy = -1,
        maxBz = -1;

    const scan = (indices: Float64Array): void => {
        for (let i = 0; i < indices.length; i++) {
            const blockIdx = indices[i];
            const bx = blockIdx % nbx;
            const byBz = Math.floor(blockIdx / nbx);
            const by = byBz % nby;
            const bz = Math.floor(byBz / nby);
            if (bx < minBx) minBx = bx;
            if (by < minBy) minBy = by;
            if (bz < minBz) minBz = bz;
            if (bx > maxBx) maxBx = bx;
            if (by > maxBy) maxBy = by;
            if (bz > maxBz) maxBz = bz;
        }
    };

    scan(buffer.getSolidBlocks());
    scan(buffer.getMixedBlocks().blockIdx);
    return maxBx < 0 ? null : { minBx, minBy, minBz, maxBx, maxBy, maxBz };
};

const cropBufferBounds = (
    buffer: BlockMaskBuffer,
    nbx: number,
    nby: number,
    nbz: number,
    gridBounds: Bounds,
    voxelResolution: number
): { gridBounds: Bounds; region: { minBx: number; minBy: number; minBz: number } } => {
    const occupied = getBufferOccupiedBounds(buffer, nbx, nby, nbz);
    if (!occupied) {
        return { gridBounds, region: { minBx: 0, minBy: 0, minBz: 0 } };
    }

    const blockSize = 4 * voxelResolution;
    const min = new Vec3(
        gridBounds.min.x + occupied.minBx * blockSize,
        gridBounds.min.y + occupied.minBy * blockSize,
        gridBounds.min.z + occupied.minBz * blockSize
    );
    return {
        gridBounds: {
            min,
            max: new Vec3(
                min.x + (occupied.maxBx - occupied.minBx + 1) * blockSize,
                min.y + (occupied.maxBy - occupied.minBy + 1) * blockSize,
                min.z + (occupied.maxBz - occupied.minBz + 1) * blockSize
            )
        },
        region: { minBx: occupied.minBx, minBy: occupied.minBy, minBz: occupied.minBz }
    };
};

const assertMutableGridFits = (
    buffer: BlockMaskBuffer,
    nbx: number,
    nby: number,
    nbz: number,
    simultaneousGrids: number
): void => {
    const totalBlocks = nbx * nby * nbz;
    if (!Number.isSafeInteger(totalBlocks) || totalBlocks > 0x100000000) {
        throw new Error(
            `Voxel mutation requires ${fmtCount(totalBlocks)} blocks, exceeding the 32-bit mutable-grid limit. Use a coarser voxel resolution or disable navigation, fill, and collision output.`
        );
    }

    const typeBytes = Math.ceil(totalBlocks / 16) * 4;
    const mixedCapacity = 2 ** Math.ceil(Math.log2(Math.max(16, Math.ceil(buffer.mixedCount / 0.7))));
    const maskBytes = mixedCapacity * 16;
    const estimatedPeak = typeBytes * simultaneousGrids + maskBytes;
    if (estimatedPeak > MAX_MUTABLE_GRID_PEAK_BYTES) {
        throw new Error(
            `Voxel mutation would require approximately ${fmtCount(Math.ceil(estimatedPeak / (1024 * 1024)))} MiB ` +
                `of mutable-grid storage, exceeding the ${MAX_MUTABLE_GRID_PEAK_BYTES / (1024 * 1024)} MiB safety limit. ` +
                'Use a coarser voxel resolution or disable navigation, fill, and collision output.'
        );
    }
};

/**
 * Options for writing a voxel octree file.
 */
type WriteVoxelOptions = {
    /** Output filename ending in .voxel.json (metadata + .voxel.bin pair) or .voxel (v2 bundle) */
    filename: string;

    /** Format version for .voxel.json output. .voxel bundles are always v2. Default: '1.1' */
    format?: VoxelFormat;

    /** Gaussian splat data to voxelize */
    dataTable: DataTable;

    /** Size of each voxel in world units. Default: 0.05 */
    voxelResolution?: number;

    /** Opacity threshold for solid voxels - voxels below this are considered empty. Default: 0.1 */
    opacityCutoff?: number;

    /** Optional function to create a GPU device for voxelization */
    createDevice?: DeviceCreator;

    /** Exterior fill radius in world units. Enables exterior fill when set. Requires navSeed; ignored without it. */
    navExteriorRadius?: number;

    /** Capsule dimensions for carve. Height of 0 disables carve. When height > 0, only voxels contactable from the seed are kept. Requires navSeed. */
    navCapsule?: { height: number; radius: number };

    /** Seed position in world space for exterior fill and carve flood fill. */
    navSeed?: NavSeed;

    /** Fill each voxel column upward from the bottom until hitting solid. Runs before carve so the carve's BFS is confined to the actual navigable bubble. Default: false */
    floorFill?: boolean;

    /** When `floorFill` is enabled, dilation radius in world units used to identify "interior" XZ columns to patch. Empty XZ areas larger than `2 * floorFillDilation` from any solid column are treated as exterior and left empty. Default: 0 (patch every empty column). */
    floorFillDilation?: number;

    /** When set, a collision mesh (.collision.glb) is generated alongside the voxel output. `true` is equivalent to `smooth`. */
    collisionMesh?: boolean | CollisionMeshShape;
};

/**
 * Metadata for a voxel octree file.
 */
interface VoxelMetadata {
    /** File format version */
    version: string;

    /** Asset metadata */
    asset: {
        /** Tool that generated the file */
        generator: string;
    };

    /** Grid bounds aligned to 4x4x4 block boundaries */
    gridBounds: { min: number[]; max: number[] };

    /** Scene bounds (in PlayCanvas coordinate space for v1.1+) */
    sceneBounds: { min: number[]; max: number[] };

    /** Size of each voxel in world units */
    voxelResolution: number;

    /** Voxels per leaf dimension (always 4) */
    leafSize: number;

    /** Maximum tree depth */
    treeDepth: number;

    /** Number of interior nodes */
    numInteriorNodes: number;

    /** Number of mixed leaf nodes */
    numMixedLeaves: number;

    /** Total number of Uint32 entries in the nodes array */
    nodeCount: number;

    /** Total number of Uint32 entries in the leafData array */
    leafDataCount: number;
}

/**
 * Crop a voxel grid and its grid bounds to the occupied block range.
 * Removes empty padding that arises from Gaussian 3-sigma extents being
 * much larger than the actual solid voxel footprint.
 *
 * @param grid - Voxelized scene data.
 * @param gridBounds - Axis-aligned bounds of the voxel grid.
 * @param voxelResolution - Size of each voxel in world units.
 * @returns Cropped grid and grid bounds.
 */
const cropToOccupied = (
    grid: SparseVoxelGrid,
    gridBounds: Bounds,
    voxelResolution: number
): { grid: SparseVoxelGrid; gridBounds: Bounds } => {
    const { nbx, nby, nbz } = grid;

    const boundsBar = logger.bar('Scanning bounds', grid.types.length);
    const occupiedBounds = grid.getOccupiedBlockBounds((done) => boundsBar.update(done));
    boundsBar.end();

    if (!occupiedBounds) {
        return { grid, gridBounds };
    }

    const { minBx, minBy, minBz, maxBx, maxBy, maxBz } = occupiedBounds;
    const cropMaxBx = maxBx + 1;
    const cropMaxBy = maxBy + 1;
    const cropMaxBz = maxBz + 1;

    if (minBx === 0 && minBy === 0 && minBz === 0 && cropMaxBx === nbx && cropMaxBy === nby && cropMaxBz === nbz) {
        return { grid, gridBounds };
    }

    const cropBar = logger.bar('Cropping grid', grid.types.length);
    const croppedGrid = grid.cropTo(minBx, minBy, minBz, cropMaxBx, cropMaxBy, cropMaxBz, (done) =>
        cropBar.update(done)
    );
    cropBar.end();

    const blockSize = 4 * voxelResolution;
    const croppedMin = new Vec3(
        gridBounds.min.x + minBx * blockSize,
        gridBounds.min.y + minBy * blockSize,
        gridBounds.min.z + minBz * blockSize
    );
    const croppedBounds: Bounds = {
        min: croppedMin,
        max: new Vec3(
            croppedMin.x + (cropMaxBx - minBx) * blockSize,
            croppedMin.y + (cropMaxBy - minBy) * blockSize,
            croppedMin.z + (cropMaxBz - minBz) * blockSize
        )
    };

    return { grid: croppedGrid, gridBounds: croppedBounds };
};

/**
 * Crop a voxel grid to fit the navigable (non-fully-solid) region tightly.
 * Since the runtime treats outside-the-grid as solid, we only need to include
 * blocks that contain at least one empty voxel. Fully-solid blocks beyond the
 * navigable boundary are redundant.
 *
 * @param grid - Voxelized scene data.
 * @param gridBounds - Axis-aligned bounds of the voxel grid.
 * @param voxelResolution - Size of each voxel in world units.
 * @returns Cropped grid and grid bounds.
 */
const cropToNavigable = (
    grid: SparseVoxelGrid,
    gridBounds: Bounds,
    voxelResolution: number
): { grid: SparseVoxelGrid; gridBounds: Bounds } => {
    const { nbx, nby, nbz } = grid;

    const boundsBar = logger.bar('Scanning bounds', grid.types.length);
    const navBounds = grid.getNavigableBlockBounds((done) => boundsBar.update(done));
    boundsBar.end();
    if (!navBounds) {
        return { grid, gridBounds };
    }

    const { minBx, minBy, minBz, maxBx, maxBy, maxBz } = navBounds;

    // Pad by 1 block on each side so the cropped grid retains the solid wall
    // blocks immediately surrounding the navigable cavity. Matches the
    // MARGIN = 1 pattern used by carve() before this re-crop strips it. The
    // collision-mesh extractors treat out-of-grid as empty, so without this
    // padding the mesh has holes wherever the cavity reaches the cropped
    // boundary; with it, the mesh extractor sees a real SOLID→EMPTY
    // transition at the cavity edge and emits a sealed wall there.
    const MARGIN = 1;
    const cropMinBx = Math.max(0, minBx - MARGIN);
    const cropMinBy = Math.max(0, minBy - MARGIN);
    const cropMinBz = Math.max(0, minBz - MARGIN);
    const cropMaxBx = Math.min(nbx, maxBx + 1 + MARGIN);
    const cropMaxBy = Math.min(nby, maxBy + 1 + MARGIN);
    const cropMaxBz = Math.min(nbz, maxBz + 1 + MARGIN);

    if (
        cropMinBx === 0 &&
        cropMinBy === 0 &&
        cropMinBz === 0 &&
        cropMaxBx === nbx &&
        cropMaxBy === nby &&
        cropMaxBz === nbz
    ) {
        return { grid, gridBounds };
    }

    const cropBar = logger.bar('Cropping grid', grid.types.length);
    const croppedGrid = grid.cropTo(cropMinBx, cropMinBy, cropMinBz, cropMaxBx, cropMaxBy, cropMaxBz, (done) =>
        cropBar.update(done)
    );
    cropBar.end();

    const blockSize = 4 * voxelResolution;
    const croppedMin = new Vec3(
        gridBounds.min.x + cropMinBx * blockSize,
        gridBounds.min.y + cropMinBy * blockSize,
        gridBounds.min.z + cropMinBz * blockSize
    );
    const croppedBounds: Bounds = {
        min: croppedMin,
        max: new Vec3(
            croppedMin.x + (cropMaxBx - cropMinBx) * blockSize,
            croppedMin.y + (cropMaxBy - cropMinBy) * blockSize,
            croppedMin.z + (cropMaxBz - cropMinBz) * blockSize
        )
    };

    return { grid: croppedGrid, gridBounds: croppedBounds };
};

/**
 * Voxel file format version to write.
 */
type VoxelFormat = '1.1' | '2';

/**
 * Extra information recorded in v2 metadata.
 *
 * @ignore
 */
type VoxelFileInfo = {
    /** Format version for `.voxel.json` output. `.voxel` bundles are always v2. Default: '1.1' */
    format?: VoxelFormat;
    /** What readers assume outside the grid. Default: 'empty' */
    outside?: VoxelOutside;
    /** Settings the voxels were generated with. */
    generation?: VoxelGeneration;
    /** Number of Gaussians the voxels were generated from. */
    sourceCount?: number;
};

/**
 * Encode an octree's node arrays in the v2 binary layout: the mixed-leaf masks (`lo, hi` u32
 * pairs, in the order the leaves appear in the BFS node array), then 2 bytes per interior node
 * in BFS order (`childMask`, `solidMask`).
 *
 * @param nodes - Octree nodes in the in-memory layout.
 * @param leafData - Mixed-leaf masks.
 * @returns The binary and the counts the metadata records.
 * @ignore
 */
const encodeVoxelV2 = (
    nodes: Uint32Array,
    leafData: Uint32Array
): { bin: Uint8Array; root: VoxelRoot; numInteriorNodes: number; numMixedLeaves: number; numNodes: number } => {
    if (nodes.length === 0) {
        return { bin: new Uint8Array(0), root: 'empty', numInteriorNodes: 0, numMixedLeaves: 0, numNodes: 0 };
    }
    if (nodes[0] === SOLID_LEAF_MARKER) {
        return { bin: new Uint8Array(0), root: 'solid', numInteriorNodes: 0, numMixedLeaves: 0, numNodes: 1 };
    }

    let numInteriorNodes = 0;
    let numMixedLeaves = 0;
    for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        if (node === SOLID_LEAF_MARKER) continue;
        if (node >>> 24 === 0) numMixedLeaves++;
        else numInteriorNodes++;
    }

    const bin = new Uint8Array(numMixedLeaves * 8 + numInteriorNodes * 2);
    const masks = new Uint32Array(bin.buffer, 0, numMixedLeaves * 2);
    let m = 0;
    let t = numMixedLeaves * 8;
    for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        if (node === SOLID_LEAF_MARKER) continue;
        const childMask = node >>> 24;
        if (childMask === 0) {
            const leaf = node & 0xffffff;
            masks[m++] = leafData[leaf * 2];
            masks[m++] = leafData[leaf * 2 + 1];
            continue;
        }
        const base = node & 0xffffff;
        let solidMask = 0;
        let k = 0;
        for (let o = 0; o < 8; o++) {
            if (!(childMask & (1 << o))) continue;
            if (nodes[base + k++] === SOLID_LEAF_MARKER) solidMask |= 1 << o;
        }
        bin[t++] = childMask;
        bin[t++] = solidMask;
    }

    return { bin, root: 'interior', numInteriorNodes, numMixedLeaves, numNodes: nodes.length };
};

/**
 * Build the v2 metadata and binary for an octree.
 *
 * @param octree - Sparse octree structure to write.
 * @param info - Extra information recorded in the metadata.
 * @returns The metadata and binary.
 * @ignore
 */
const buildVoxelV2 = (octree: SparseOctree, info: VoxelFileInfo): { metadata: VoxelMetadataV2; bin: Uint8Array } => {
    const blockSize = 4 * octree.voxelResolution;
    const min = octree.gridBounds.min;
    const max = octree.gridBounds.max;
    const originBlock: [number, number, number] = [
        Math.round(min.x / blockSize),
        Math.round(min.y / blockSize),
        Math.round(min.z / blockSize)
    ];
    const blocks: [number, number, number] = [
        Math.round((max.x - min.x) / blockSize),
        Math.round((max.y - min.y) / blockSize),
        Math.round((max.z - min.z) / blockSize)
    ];
    if (octree.nodes.length > 0 && voxelTreeDepth(blocks) !== octree.treeDepth) {
        throw new Error(
            `writeVoxel: octree depth ${octree.treeDepth} does not match the depth ${voxelTreeDepth(blocks)} derived from the grid size`
        );
    }

    const encoded = encodeVoxelV2(octree.nodes, octree.leafData);
    const metadata: VoxelMetadataV2 = {
        version: '2.0',
        asset: {
            generator: `splat-transform v${version}`
        },
        frame: 'playcanvas',
        outside: info.outside ?? 'empty',
        voxelSize: octree.voxelResolution,
        originBlock,
        blocks,
        root: encoded.root,
        numInteriorNodes: encoded.numInteriorNodes,
        numMixedLeaves: encoded.numMixedLeaves,
        numNodes: encoded.numNodes,
        binByteLength: encoded.bin.byteLength,
        ...(info.generation ? { generation: info.generation } : {}),
        source: {
            ...(info.sourceCount !== undefined ? { count: info.sourceCount } : {}),
            bounds: {
                min: [octree.sceneBounds.min.x, octree.sceneBounds.min.y, octree.sceneBounds.min.z],
                max: [octree.sceneBounds.max.x, octree.sceneBounds.max.y, octree.sceneBounds.max.z]
            }
        } as VoxelMetadataV2['source']
    };
    return { metadata, bin: encoded.bin };
};

/**
 * Write octree data to files. A `.voxel.json` filename writes the metadata and its `.voxel.bin`
 * next to it, as v1.1 (the default) or v2 (`info.format: '2'`). A `.voxel` filename writes a v2
 * bundle: a zip holding `<name>.voxel.json` and `<name>.voxel.bin`, stored uncompressed with each
 * entry's data starting on a 4-byte boundary.
 *
 * @param fs - File system for writing output files.
 * @param filename - Output filename ending in `.voxel.json` or `.voxel`.
 * @param octree - Sparse octree structure to write.
 * @param info - Format version and extra v2 metadata.
 */
const writeOctreeFiles = async (
    fs: FileSystem,
    filename: string,
    octree: SparseOctree,
    info: VoxelFileInfo = {}
): Promise<void> => {
    const bundle = filename.toLowerCase().endsWith('.voxel');
    if (bundle && info.format === '1.1') {
        throw new Error('writeVoxel: .voxel bundles are v2 only; write a .voxel.json pair for v1.1');
    }

    if (bundle || info.format === '2') {
        const { metadata, bin } = buildVoxelV2(octree, info);
        const jsonBytes = new TextEncoder().encode(JSON.stringify(metadata, null, 2));
        if (bundle) {
            const name = basename(filename).slice(0, -'.voxel'.length);
            const bundleWriter = await fs.createWriter(filename);
            const zipFs = new ZipFileSystem(bundleWriter, { align: 4 });
            await writeFile(zipFs, `${name}.voxel.json`, jsonBytes);
            await writeFile(zipFs, `${name}.voxel.bin`, bin);
            await zipFs.close();
            logWrittenFile(basename(filename), bundleWriter.bytesWritten);
        } else {
            await writeFile(fs, filename, jsonBytes);
            logWrittenFile(basename(filename), jsonBytes.byteLength);
            const binFilename = filename.replace(/\.voxel\.json$/i, '.voxel.bin');
            await writeFile(fs, binFilename, bin);
            logWrittenFile(basename(binFilename), bin.byteLength);
        }
        return;
    }

    const jsonFilename = filename;
    // Build metadata object
    const metadata: VoxelMetadata = {
        version: '1.1',
        asset: {
            generator: `splat-transform v${version}`
        },
        gridBounds: {
            min: [octree.gridBounds.min.x, octree.gridBounds.min.y, octree.gridBounds.min.z],
            max: [octree.gridBounds.max.x, octree.gridBounds.max.y, octree.gridBounds.max.z]
        },
        sceneBounds: {
            min: [octree.sceneBounds.min.x, octree.sceneBounds.min.y, octree.sceneBounds.min.z],
            max: [octree.sceneBounds.max.x, octree.sceneBounds.max.y, octree.sceneBounds.max.z]
        },
        voxelResolution: octree.voxelResolution,
        leafSize: octree.leafSize,
        treeDepth: octree.treeDepth,
        numInteriorNodes: octree.numInteriorNodes,
        numMixedLeaves: octree.numMixedLeaves,
        nodeCount: octree.nodes.length,
        leafDataCount: octree.leafData.length
    };

    const jsonBytes = new TextEncoder().encode(JSON.stringify(metadata, null, 2));
    await writeFile(fs, jsonFilename, jsonBytes);
    logWrittenFile(basename(jsonFilename), jsonBytes.byteLength);

    const binFilename = jsonFilename.replace('.voxel.json', '.voxel.bin');

    const binarySize = (octree.nodes.length + octree.leafData.length) * 4;
    const buffer = new ArrayBuffer(binarySize);
    const view = new Uint32Array(buffer);
    view.set(octree.nodes, 0);
    view.set(octree.leafData, octree.nodes.length);

    await writeFile(fs, binFilename, new Uint8Array(buffer));
    logWrittenFile(basename(binFilename), binarySize);
};

/**
 * Voxelizes Gaussian splat data and writes the result as a sparse voxel octree.
 *
 * This function performs GPU-accelerated voxelization of Gaussian splat data
 * and outputs two or three files:
 * - `filename` (.voxel.json) - JSON metadata including bounds, resolution, and array sizes
 * - Corresponding .voxel.bin - Binary octree data (nodes + leafData as Uint32 arrays)
 * - Corresponding .collision.glb - Triangle mesh extracted from the voxel output (GLB format, optional)
 *
 * The binary file layout is:
 * - Bytes 0 to (nodeCount * 4 - 1): nodes array (Uint32, little-endian)
 * - Bytes (nodeCount * 4) to end: leafData array (Uint32, little-endian)
 *
 * @param options - Options including filename, data, and voxelization settings.
 * @param fs - File system for writing output files.
 *
 * @example
 * ```ts
 * import { writeVoxel, MemoryFileSystem } from '@playcanvas/splat-transform';
 *
 * const fs = new MemoryFileSystem();
 * await writeVoxel({
 *     filename: 'scene.voxel.json',
 *     dataTable: myDataTable,
 *     voxelResolution: 0.05,
 *     opacityCutoff: 0.1,
 *     collisionMesh: true,
 *     createDevice: async () => myGraphicsDevice
 * }, fs);
 * ```
 */
const writeVoxel = async (options: WriteVoxelOptions, fs: FileSystem): Promise<void> => {
    const {
        filename,
        format,
        dataTable: input,
        voxelResolution = 0.05,
        opacityCutoff = 0.1,
        createDevice,
        navExteriorRadius,
        floorFill = false,
        floorFillDilation = 0,
        navCapsule,
        navSeed,
        collisionMesh = false
    } = options;

    if (!createDevice) {
        throw new Error('writeVoxel requires a createDevice function for GPU voxelization');
    }
    const dataTable = withOpacityLogit(input);

    const collisionMeshShape = (() => {
        if (collisionMesh === false || collisionMesh === undefined) return null;
        if (collisionMesh === true) return 'smooth';
        if (collisionMesh === 'smooth' || collisionMesh === 'faces') return collisionMesh;
        throw new Error(
            `Invalid collisionMesh value: ${String(collisionMesh)}. Expected true, false, "smooth", or "faces"`
        );
    })();

    if (navCapsule && !navSeed) {
        logger.warn('navCapsule requires navSeed for nav carving, skipping nav carving');
    }
    const hasNav = !!(navCapsule && navSeed && navCapsule.height > 0);
    const hasFillExterior = !!(navExteriorRadius && navSeed);
    const hasFloorFill = floorFill;

    // Build a DataTable in engine space containing only the columns needed
    // for voxelization (no SH, so SH rotation cost is never paid).
    const voxelColumns = [
        'x',
        'y',
        'z',
        'rot_0',
        'rot_1',
        'rot_2',
        'rot_3',
        'scale_0',
        'scale_1',
        'scale_2',
        'opacity'
    ];
    const missingColumns = voxelColumns.filter((name) => !dataTable.hasColumn(name));
    if (missingColumns.length > 0) {
        throw new Error(`writeVoxel: missing required column(s): ${missingColumns.join(', ')}`);
    }
    const delta = computeWriteTransform(dataTable.transform, Transform.IDENTITY);
    let cols: ReturnType<typeof transformColumns> | null = transformColumns(dataTable, voxelColumns, delta);
    let pcDataTable: DataTable | null = new DataTable(voxelColumns.map((name) => new Column(name, cols!.get(name)!)));

    let extentsResult: ReturnType<typeof computeGaussianExtents> | null = computeGaussianExtents(pcDataTable);
    const bounds = extentsResult.sceneBounds;

    const g = logger.group('Build voxels');

    // gpuVoxelization is the only resource not owned by a scope; its
    // destruction is the sole job of the finally below. Open scopes on the
    // error path are reaped by the embedder's logger.error() -> unwindAll.
    let gpuVoxelization: GpuVoxelization | null = null;
    let gpuDilation: GpuDilation | null = null;
    let bvh: GaussianBVH | null = null;
    try {
        const bvhSub = logger.group('Building BVH');
        logger.debug(
            `scene extents: (${bounds.min.x.toFixed(2)},${bounds.min.y.toFixed(2)},${bounds.min.z.toFixed(2)}) - (${bounds.max.x.toFixed(2)},${bounds.max.y.toFixed(2)},${bounds.max.z.toFixed(2)})`
        );

        bvh = new GaussianBVH(pcDataTable, extentsResult.extents);
        bvhSub.end();

        const device = await createDevice();
        gpuVoxelization = new GpuVoxelization(device);
        gpuVoxelization.uploadAllGaussians(pcDataTable, extentsResult.extents);

        // Align grid bounds to block boundaries BEFORE voxelization so the
        // block coordinates used during voxelization match what the reader
        // expects. fillExterior and fillFloor both need a margin of empty
        // voxels outside the splat's tight 3-sigma extents to do their job:
        // fillExterior so the boundary-face flood seeds survive its dilation
        // (notably below the floor), fillFloor so its column walk has empty
        // XZ columns to convert into wall pillars and the dilation halo to
        // extend the floor footprint outward.
        //
        // Lateral pad combines both as `dilation_radius + 1` voxels per side.
        // Vertical pad is only contributed by exteriorPad — fillFloor's
        // dilation is XZ-only, and Y padding would extend the wall pillars
        // above the splat's natural ceiling and below its floor.
        const exteriorPad = hasFillExterior
            ? (Math.ceil(navExteriorRadius! / voxelResolution) + 1) * voxelResolution
            : 0;
        const floorPad = hasFloorFill ? (Math.ceil(floorFillDilation / voxelResolution) + 1) * voxelResolution : 0;
        const padXZ = Math.max(exteriorPad, floorPad);
        const padY = exteriorPad;
        let gridBounds = alignGridBounds(
            bounds.min.x - padXZ,
            bounds.min.y - padY,
            bounds.min.z - padXZ,
            bounds.max.x + padXZ,
            bounds.max.y + padY,
            bounds.max.z + padXZ,
            voxelResolution
        );

        const buffer = await voxelizeToBuffer(bvh, gpuVoxelization, gridBounds, voxelResolution, opacityCutoff);
        bvh = null;
        pcDataTable = null;
        extentsResult = null;
        cols = null;

        gpuVoxelization.destroy();
        gpuVoxelization = null;

        const filterSub = logger.group('Filtering');
        const nbxInit = Math.round((gridBounds.max.x - gridBounds.min.x) / (4 * voxelResolution));
        const nbyInit = Math.round((gridBounds.max.y - gridBounds.min.y) / (4 * voxelResolution));
        const nbzInit = Math.round((gridBounds.max.z - gridBounds.min.z) / (4 * voxelResolution));
        const filteredBuffer = filterAndFillBlocks(buffer, nbxInit, nbyInit, nbzInit, MAX_V1_MIXED_LEAVES);
        buffer.clear();
        filterSub.end();

        const needsMutableGrid = hasFillExterior || hasFloorFill || hasNav || collisionMeshShape !== null;
        let glbBytes: Uint8Array | null = null;
        let octree: SparseOctree;

        if (!needsMutableGrid) {
            const cropSub = logger.group('Cropping');
            const cropped = cropBufferBounds(filteredBuffer, nbxInit, nbyInit, nbzInit, gridBounds, voxelResolution);
            gridBounds = cropped.gridBounds;
            cropSub.end();

            octree = buildSparseOctreeFromBuffer(
                filteredBuffer,
                nbxInit,
                nbyInit,
                nbzInit,
                gridBounds,
                bounds,
                voxelResolution,
                cropped.region
            );
            filteredBuffer.clear();
        } else {
            const simultaneousGrids = hasFillExterior || hasFloorFill || hasNav ? 4 : 2;
            assertMutableGridFits(filteredBuffer, nbxInit, nbyInit, nbzInit, simultaneousGrids);

            const loadSub = logger.group('Loading grid');
            const nxInit = nbxInit * 4;
            const nyInit = nbyInit * 4;
            const nzInit = nbzInit * 4;
            const loadBar = logger.bar('Loading grid', Math.max(1, filteredBuffer.count));
            let grid = SparseVoxelGrid.fromBuffer(filteredBuffer, nxInit, nyInit, nzInit, (done, total) =>
                loadBar.update(Math.min(done, total))
            );
            loadBar.end();
            filteredBuffer.clear();
            loadSub.end();

            // Reuse the same device for GPU dilation across exterior, floor, carve.
            const needsGpuDilation = hasFillExterior || hasNav || (hasFloorFill && floorFillDilation > 0);
            if (needsGpuDilation) {
                gpuDilation = new GpuDilation(device);
            }

            if (hasFillExterior) {
                const sub = logger.group('Fill exterior');
                const fillResult = await fillExterior(
                    grid,
                    gridBounds,
                    voxelResolution,
                    navExteriorRadius!,
                    navSeed!,
                    gpuDilation!
                );
                grid = fillResult.grid;
                gridBounds = fillResult.gridBounds;
                sub.end();
            }

            if (hasFloorFill) {
                const sub = logger.group('Fill floor');
                const floorResult = await fillFloor(grid, gridBounds, voxelResolution, floorFillDilation, gpuDilation);
                grid = floorResult.grid;
                gridBounds = floorResult.gridBounds;
                sub.end();
            }

            if (hasNav) {
                const sub = logger.group('Carve');
                const navResult = await carve(
                    grid,
                    gridBounds,
                    voxelResolution,
                    navCapsule!.height,
                    navCapsule!.radius,
                    navSeed!,
                    gpuDilation!
                );
                grid = navResult.grid;
                gridBounds = navResult.gridBounds;
                sub.end();
            }

            const cropSub = logger.group('Cropping');
            const finalCrop =
                hasFillExterior || hasFloorFill
                    ? cropToNavigable(grid, gridBounds, voxelResolution)
                    : cropToOccupied(grid, gridBounds, voxelResolution);
            grid = finalCrop.grid;
            gridBounds = finalCrop.gridBounds;
            cropSub.end();

            gpuDilation?.destroy();
            gpuDilation = null;

            glbBytes = collisionMeshShape
                ? buildCollisionMesh(grid, gridBounds, voxelResolution, collisionMeshShape)
                : null;

            octree = buildSparseOctree(grid, gridBounds, bounds, voxelResolution, { consumeGrid: true });
        }

        logger.info(`octree depth: ${octree.treeDepth}`);
        logger.info(`interior nodes: ${fmtCount(octree.numInteriorNodes)}`);
        logger.info(`mixed leaves: ${fmtCount(octree.numMixedLeaves)}`);

        const writingSub = logger.group('Writing');
        await writeOctreeFiles(fs, filename, octree, {
            format,
            outside: hasFillExterior ? 'solid' : 'empty',
            generation: {
                opacityCutoff,
                exteriorFill: hasFillExterior ? { radius: navExteriorRadius! } : null,
                floorFill: hasFloorFill ? { dilation: floorFillDilation } : null,
                carve: hasNav ? { height: navCapsule!.height, radius: navCapsule!.radius } : null,
                seed: hasFillExterior || hasNav ? [navSeed!.x, navSeed!.y, navSeed!.z] : null
            },
            sourceCount: input.numRows
        });

        if (glbBytes) {
            const glbFilename = filename.replace(/\.voxel(\.json)?$/i, '.collision.glb');
            await writeFile(fs, glbFilename, glbBytes);
            logWrittenFile(basename(glbFilename), glbBytes.length);
        }
        writingSub.end();

        g.end();
    } finally {
        gpuVoxelization?.destroy();
        gpuDilation?.destroy();
    }
};

export { writeVoxel, writeOctreeFiles, encodeVoxelV2, type WriteVoxelOptions, type VoxelMetadata, type VoxelFormat };
