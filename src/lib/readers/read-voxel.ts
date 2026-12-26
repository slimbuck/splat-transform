/**
 * Marker for a fully solid leaf in the in-memory node array (child mask 0xFF, offset 0).
 */
const SOLID_LEAF = 0xff000000 >>> 0;

/**
 * Space the voxel grid is in. `playcanvas` is right-handed, +Y up: the space a splat entity
 * with the usual 180° rotation about Z renders in.
 */
type VoxelFrame = 'playcanvas';

/**
 * What a reader assumes for points outside the grid.
 */
type VoxelOutside = 'empty' | 'solid';

/**
 * Type of the octree root in a v2 file.
 */
type VoxelRoot = 'empty' | 'solid' | 'interior';

/**
 * Settings the voxels were generated with (v2 metadata).
 */
interface VoxelGeneration {
    /** Opacity threshold for solid voxels. */
    opacityCutoff: number;

    /** Exterior fill radius, or null when exterior fill didn't run. */
    exteriorFill: { radius: number } | null;

    /** Floor fill dilation, or null when floor fill didn't run. */
    floorFill: { dilation: number } | null;

    /** Carve capsule, or null when carve didn't run. */
    carve: { height: number; radius: number } | null;

    /** Seed position in the file's frame, or null when no fill or carve used it. */
    seed: [number, number, number] | null;
}

/**
 * Lighting metadata (v2): a second octree at the collision grid's voxel size, a colour per block
 * a ray can hit, and an optional distant map, all in `.voxel.light.bin`.
 */
interface VoxelLightingInfo {
    /** Lighting grid min corner in blocks. */
    originBlock: [number, number, number];

    /** Lighting grid size in blocks. */
    blocks: [number, number, number];

    /** Type of the lighting octree root. */
    root: VoxelRoot;

    /** Number of interior nodes in the lighting octree. */
    numInteriorNodes: number;

    /** Number of mixed leaves in the lighting octree. */
    numMixedLeaves: number;

    /** Total number of nodes in the rebuilt lighting node array. */
    numNodes: number;

    /** Block colours: `rgbp` is PlayCanvas RGBP, 4 bytes per block. */
    color: { codec: 'rgbp'; count: number };

    /** Distant map (octahedral, RGBP texels, all-zero = uncovered), or null. */
    distant: { codec: 'rgbp'; mapping: 'octahedral'; size: number } | null;

    /** Byte length of the `.voxel.light.bin`. */
    byteLength: number;
}

/**
 * Decoded lighting part of a v2 file.
 */
interface VoxelLightingData {
    /** Lighting grid min corner in blocks. */
    originBlock: [number, number, number];

    /** Lighting grid size in blocks. */
    blocks: [number, number, number];

    /** Lighting octree depth in block levels. */
    treeDepth: number;

    /** Lighting octree nodes, in the same in-memory layout as {@link VoxelData.nodes}. */
    nodes: Uint32Array;

    /** Lighting octree mixed-leaf masks. */
    leafData: Uint32Array;

    /** Sorted block keys `bx + nbx * (by + nby * bz)`, local to the lighting grid. */
    keys: Uint32Array;

    /** RGBP colours, 4 bytes per key. */
    colors: Uint8Array;

    /** Distant map, `size² × 4` RGBP bytes in rows along z, or null. */
    distant: { size: number; data: Uint8Array } | null;
}

/**
 * Metadata of a v2 `.voxel.json` file.
 */
interface VoxelMetadataV2 {
    /** Format version, `major.minor` (`"2.0"`). */
    version: string;

    /** Asset metadata. */
    asset: { generator: string };

    /** Space the grid is in. */
    frame: VoxelFrame;

    /** What readers assume outside the grid. */
    outside: VoxelOutside;

    /** Size of each voxel in world units. */
    voxelSize: number;

    /** Grid min corner in blocks of 4×4×4 voxels. World min = `originBlock * 4 * voxelSize`. */
    originBlock: [number, number, number];

    /** Grid size in blocks. */
    blocks: [number, number, number];

    /** Type of the octree root. */
    root: VoxelRoot;

    /** Number of interior nodes (2 bytes each in the topology). */
    numInteriorNodes: number;

    /** Number of mixed leaves (8 bytes each in the leaf masks). */
    numMixedLeaves: number;

    /** Total number of nodes in the rebuilt node array. */
    numNodes: number;

    /** Expected byte length of the `.voxel.bin`. */
    binByteLength: number;

    /** Present when the file has lighting voxels in a `.voxel.light.bin`. */
    lighting?: VoxelLightingInfo;

    /** Settings the voxels were generated with. */
    generation?: VoxelGeneration;

    /** The splat the voxels were generated from. */
    source?: { count: number; bounds: { min: number[]; max: number[] } };
}

/**
 * A decoded voxel file. `nodes` and `leafData` use the in-memory layout shared by every
 * version: each node is a u32 with an 8-bit child mask and a 24-bit first-child index (BFS
 * order), `0xFF000000` for a solid leaf, or the mixed-leaf index for a mixed leaf; `leafData`
 * holds a `lo, hi` u32 pair (the 4×4×4 voxel mask) per mixed leaf.
 */
interface VoxelData {
    /** Version string from the file. */
    version: string;

    /** Space the grid is in. */
    frame: VoxelFrame;

    /** What to assume outside the grid. */
    outside: VoxelOutside;

    /** Size of each voxel in world units. */
    voxelSize: number;

    /** Grid min corner in blocks. */
    originBlock: [number, number, number];

    /** Grid size in blocks. */
    blocks: [number, number, number];

    /** Octree depth in block levels. */
    treeDepth: number;

    /** Octree nodes. */
    nodes: Uint32Array;

    /** Mixed-leaf voxel masks. */
    leafData: Uint32Array;

    /** Lighting voxels, when the file has them and the lighting bytes were passed. */
    lighting?: VoxelLightingData;
}

const popcount8 = (v: number): number => {
    v -= (v >> 1) & 0x55;
    v = (v & 0x33) + ((v >> 2) & 0x33);
    return (v + (v >> 4)) & 0x0f;
};

/**
 * Octree depth for a grid size in blocks: the smallest d >= 1 with 2^d >= the largest axis.
 *
 * @param blocks - Grid size in blocks.
 * @returns Depth in block levels.
 * @ignore
 */
const voxelTreeDepth = (blocks: ArrayLike<number>): number => {
    const maxBlocks = Math.max(blocks[0], blocks[1], blocks[2]);
    let depth = 1;
    while (2 ** depth < maxBlocks) depth++;
    return depth;
};

const parseVersion = (version: unknown): [number, number] => {
    const m = typeof version === 'string' ? /^(\d+)\.(\d+)$/.exec(version) : null;
    if (!m) {
        throw new Error(`readVoxel: invalid version ${JSON.stringify(version)}`);
    }
    return [parseInt(m[1], 10), parseInt(m[2], 10)];
};

// u32 view over little-endian bytes, without copying when the offset is aligned
const u32View = (bytes: Uint8Array, byteOffset: number, length: number): Uint32Array => {
    const start = bytes.byteOffset + byteOffset;
    if (start % 4 === 0) {
        return new Uint32Array(bytes.buffer, start, length);
    }
    return new Uint32Array(bytes.slice(byteOffset, byteOffset + length * 4).buffer);
};

/**
 * Rebuild the in-memory node array from a v2 topology: 2 bytes per interior node in BFS order,
 * `childMask` then `solidMask`. A present, non-solid child is an interior node above block level
 * and a mixed leaf at block level.
 *
 * @param topology - The topology bytes.
 * @param numInteriorNodes - Number of interior nodes.
 * @param numNodes - Total node count to allocate.
 * @param numMixedLeaves - Number of mixed leaves expected.
 * @param treeDepth - Octree depth in block levels.
 * @returns The node array.
 * @ignore
 */
const decodeVoxelTopology = (
    topology: Uint8Array,
    numInteriorNodes: number,
    numNodes: number,
    numMixedLeaves: number,
    treeDepth: number
): Uint32Array => {
    const nodes = new Uint32Array(numNodes);
    // node index and cell level (log2 of the cell size in blocks) of each interior node
    const pos = new Uint32Array(numInteriorNodes);
    const level = new Uint8Array(numInteriorNodes);
    level[0] = treeDepth;
    let numInterior = 1;
    let next = 1;
    let leaf = 0;
    for (let k = 0; k < numInteriorNodes; k++) {
        if (k >= numInterior) {
            throw new Error('readVoxel: topology has more interior nodes than the tree references');
        }
        const childMask = topology[k * 2];
        const solidMask = topology[k * 2 + 1];
        if (childMask === 0 || (solidMask & ~childMask) !== 0) {
            throw new Error(`readVoxel: invalid masks at interior node ${k}`);
        }
        if (next + popcount8(childMask) > numNodes) {
            throw new Error('readVoxel: topology exceeds numNodes');
        }
        nodes[pos[k]] = ((childMask << 24) | next) >>> 0;
        const childLevel = level[k] - 1;
        for (let o = 0; o < 8; o++) {
            if (!(childMask & (1 << o))) continue;
            const p = next++;
            if (solidMask & (1 << o)) {
                nodes[p] = SOLID_LEAF;
            } else if (childLevel === 0) {
                nodes[p] = leaf++;
            } else {
                if (numInterior >= numInteriorNodes) {
                    throw new Error('readVoxel: tree references more interior nodes than the topology holds');
                }
                pos[numInterior] = p;
                level[numInterior++] = childLevel;
            }
        }
    }
    if (next !== numNodes || leaf !== numMixedLeaves || numInterior !== numInteriorNodes) {
        throw new Error(
            `readVoxel: topology decoded to ${next} nodes, ${leaf} mixed leaves and ${numInterior} interior nodes; ` +
                `metadata says ${numNodes}, ${numMixedLeaves} and ${numInteriorNodes}`
        );
    }
    return nodes;
};

/**
 * Rebuild an octree's node array from its root type, counts and topology bytes.
 *
 * @param root - Root type.
 * @param counts - Node counts from the metadata.
 * @param counts.numInteriorNodes - Interior nodes.
 * @param counts.numMixedLeaves - Mixed leaves.
 * @param counts.numNodes - Total nodes.
 * @param topology - The topology bytes.
 * @param treeDepth - Octree depth in block levels.
 * @returns The node array.
 * @ignore
 */
const decodeOctree = (
    root: VoxelRoot,
    counts: { numInteriorNodes: number; numMixedLeaves: number; numNodes: number },
    topology: Uint8Array,
    treeDepth: number
): Uint32Array => {
    const { numInteriorNodes, numMixedLeaves, numNodes } = counts;
    if (root === 'empty') {
        if (numNodes !== 0 || numInteriorNodes !== 0 || numMixedLeaves !== 0) {
            throw new Error('readVoxel: empty root with non-zero counts');
        }
        return new Uint32Array(0);
    }
    if (root === 'solid') {
        if (numNodes !== 1 || numInteriorNodes !== 0 || numMixedLeaves !== 0) {
            throw new Error('readVoxel: solid root with unexpected counts');
        }
        return new Uint32Array([SOLID_LEAF]);
    }
    if (root === 'interior') {
        if (numInteriorNodes === 0) {
            throw new Error('readVoxel: interior root with no interior nodes');
        }
        return decodeVoxelTopology(topology, numInteriorNodes, numNodes, numMixedLeaves, treeDepth);
    }
    throw new Error(`readVoxel: invalid root ${JSON.stringify(root)}`);
};

/**
 * Decode a `.voxel.light.bin`: the lighting octree (leaf masks, topology), padding to a 4-byte
 * boundary, RGBP colours, the distant map, then the sorted block keys as LEB128 deltas.
 *
 * @param info - The metadata's `lighting` field.
 * @param bytes - The lighting file bytes.
 * @returns The decoded lighting part.
 * @ignore
 */
const decodeVoxelLighting = (info: VoxelLightingInfo, bytes: Uint8Array): VoxelLightingData => {
    if (info.color?.codec !== 'rgbp') {
        throw new Error(`readVoxel: unknown lighting colour codec ${JSON.stringify(info.color?.codec)}`);
    }
    if (info.distant && (info.distant.codec !== 'rgbp' || info.distant.mapping !== 'octahedral')) {
        throw new Error('readVoxel: unknown distant map encoding');
    }
    if (bytes.byteLength !== info.byteLength) {
        throw new Error(
            `readVoxel: .voxel.light.bin is ${bytes.byteLength} bytes, metadata expects ${info.byteLength}`
        );
    }
    const blocks = info.blocks.slice(0, 3) as [number, number, number];
    const treeDepth = voxelTreeDepth(blocks);
    const masksBytes = info.numMixedLeaves * 8;
    const treeBytes = masksBytes + info.numInteriorNodes * 2;
    const nodes = decodeOctree(info.root, info, bytes.subarray(masksBytes, treeBytes), treeDepth);

    const { count } = info.color;
    const colorOffset = (treeBytes + 3) & ~3;
    const distantSize = info.distant ? info.distant.size : 0;
    const distantOffset = colorOffset + count * 4;
    let p = distantOffset + distantSize * distantSize * 4;
    if (p > bytes.length) throw new Error('readVoxel: .voxel.light.bin is too short for its counts');
    const keys = new Uint32Array(count);
    let prev = 0;
    for (let i = 0; i < count; i++) {
        let v = 0;
        let mul = 1;
        let b;
        do {
            if (p >= bytes.length) throw new Error('readVoxel: truncated lighting keys');
            b = bytes[p++];
            v += (b & 127) * mul;
            mul *= 128;
        } while (b & 128);
        prev += v;
        if (i > 0 && v === 0) throw new Error('readVoxel: lighting keys are not strictly increasing');
        if (prev > 0xffffffff) throw new Error('readVoxel: lighting key exceeds 32 bits');
        keys[i] = prev;
    }
    if (p !== bytes.length) throw new Error('readVoxel: trailing bytes after lighting keys');
    return {
        originBlock: info.originBlock.slice(0, 3) as [number, number, number],
        blocks,
        treeDepth,
        nodes,
        leafData: u32View(bytes, 0, info.numMixedLeaves * 2),
        keys,
        colors: bytes.subarray(colorOffset, colorOffset + count * 4),
        distant: info.distant
            ? { size: distantSize, data: bytes.subarray(distantOffset, distantOffset + distantSize * distantSize * 4) }
            : null
    };
};

const readV2 = (metadata: VoxelMetadataV2, bin: Uint8Array, lightBin?: Uint8Array): VoxelData => {
    if (metadata.frame !== 'playcanvas') {
        throw new Error(`readVoxel: unknown frame ${JSON.stringify(metadata.frame)}`);
    }
    if (metadata.outside !== 'empty' && metadata.outside !== 'solid') {
        throw new Error(`readVoxel: invalid outside ${JSON.stringify(metadata.outside)}`);
    }
    if (bin.byteLength !== metadata.binByteLength) {
        throw new Error(
            `readVoxel: .voxel.bin is ${bin.byteLength} bytes, metadata expects ${metadata.binByteLength}. ` +
                'The two files are probably from different exports.'
        );
    }
    const { numInteriorNodes, numMixedLeaves } = metadata;
    const masksBytes = numMixedLeaves * 8;
    if (masksBytes + numInteriorNodes * 2 !== bin.byteLength) {
        throw new Error('readVoxel: counts do not match the binary size');
    }
    const blocks = metadata.blocks.slice(0, 3) as [number, number, number];
    const treeDepth = voxelTreeDepth(blocks);
    const nodes = decodeOctree(
        metadata.root,
        metadata,
        bin.subarray(masksBytes, masksBytes + numInteriorNodes * 2),
        treeDepth
    );

    return {
        version: metadata.version,
        frame: metadata.frame,
        outside: metadata.outside,
        voxelSize: metadata.voxelSize,
        originBlock: metadata.originBlock.slice(0, 3) as [number, number, number],
        blocks,
        treeDepth,
        nodes,
        leafData: u32View(bin, 0, numMixedLeaves * 2),
        ...(metadata.lighting && lightBin ? { lighting: decodeVoxelLighting(metadata.lighting, lightBin) } : {})
    };
};

// the v1.1 fields readV1 uses
type VoxelMetadataV1 = {
    version: string;
    gridBounds: { min: number[]; max: number[] };
    voxelResolution: number;
    treeDepth: number;
    nodeCount: number;
    leafDataCount: number;
};

const readV1 = (metadata: VoxelMetadataV1, bin: Uint8Array): VoxelData => {
    const { nodeCount, leafDataCount, voxelResolution, gridBounds, treeDepth } = metadata;
    if ((nodeCount + leafDataCount) * 4 !== bin.byteLength) {
        throw new Error(
            `readVoxel: .voxel.bin is ${bin.byteLength} bytes, metadata expects ${(nodeCount + leafDataCount) * 4}`
        );
    }
    const blockSize = 4 * voxelResolution;
    const originBlock = [0, 1, 2].map((i) => Math.round(gridBounds.min[i] / blockSize)) as [number, number, number];
    const blocks = [0, 1, 2].map((i) => Math.round((gridBounds.max[i] - gridBounds.min[i]) / blockSize)) as [
        number,
        number,
        number
    ];
    return {
        version: metadata.version,
        frame: 'playcanvas',
        outside: 'empty',
        voxelSize: voxelResolution,
        originBlock,
        blocks,
        treeDepth,
        nodes: u32View(bin, 0, nodeCount),
        leafData: u32View(bin, nodeCount * 4, leafDataCount)
    };
};

/**
 * Decode a voxel file pair: the `.voxel.json` metadata and the `.voxel.bin` bytes. Reads
 * version 2.x and 1.1 (1.0 used a different frame and is rejected), validates the metadata
 * against the binary, and returns the octree in the in-memory layout shared by all versions.
 * Where the binary is suitably aligned the returned arrays are views over `bin`, not copies.
 *
 * This is the reference decoder for the format specified in `spec/voxel/voxel-format.md`.
 *
 * @param metadata - The parsed `.voxel.json`, or its text.
 * @param bin - The `.voxel.bin` bytes.
 * @param lightBin - The `.voxel.light.bin` bytes, when the metadata has `lighting` and it is wanted.
 * @returns The decoded voxel data.
 * @throws Error if the version is unsupported or the files don't match.
 * @example
 * ```ts
 * const data = readVoxel(await (await fetch('scene.voxel.json')).text(),
 *     new Uint8Array(await (await fetch('scene.voxel.bin')).arrayBuffer()));
 * console.log(data.blocks, data.nodes.length);
 * ```
 */
const readVoxel = (metadata: string | object, bin: Uint8Array, lightBin?: Uint8Array): VoxelData => {
    const meta = (typeof metadata === 'string' ? JSON.parse(metadata) : metadata) as { version?: unknown };
    const [major, minor] = parseVersion(meta.version);
    if (major === 2) {
        return readV2(meta as VoxelMetadataV2, bin, lightBin);
    }
    if (major === 1 && minor >= 1) {
        return readV1(meta as VoxelMetadataV1, bin);
    }
    throw new Error(`readVoxel: unsupported voxel format version ${String(meta.version)}`);
};

export { readVoxel, decodeVoxelTopology, voxelTreeDepth, SOLID_LEAF };
export type {
    VoxelData,
    VoxelMetadataV2,
    VoxelGeneration,
    VoxelFrame,
    VoxelOutside,
    VoxelRoot,
    VoxelLightingInfo,
    VoxelLightingData
};
