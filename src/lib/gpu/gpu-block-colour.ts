import type { GraphicsDevice } from 'playcanvas';
import {
    BUFFERUSAGE_COPY_DST,
    BUFFERUSAGE_COPY_SRC,
    SHADERLANGUAGE_WGSL,
    SHADERSTAGE_COMPUTE,
    UNIFORMTYPE_FLOAT,
    UNIFORMTYPE_UINT,
    BindGroupFormat,
    BindStorageBufferFormat,
    BindUniformBufferFormat,
    Compute,
    Shader,
    StorageBuffer,
    UniformBufferFormat,
    UniformFormat
} from 'playcanvas';

import type { BatchSpec } from './gpu-voxelization';
import { GpuVoxelization } from './gpu-voxelization';

/**
 * Scale of the unorm16 baked Gaussian colours: a stored 1.0 is this colour value.
 *
 * @ignore
 */
const GAUSSIAN_COLOUR_SCALE = 4;

/**
 * Ray steps (one voxel each) of the see-through kernel: the first is the air voxel in front of
 * the face, the rest go into and through the surface.
 *
 * @ignore
 */
const SEE_BINS = 12;

/** Mask words per block: (lo, hi) exposed-face bits for each of the six directions. */
const MASK_WORDS = 12;

/**
 * WGSL for see-through block colour. Each exposed face of each surface voxel casts a
 * ray inward along the face normal, starting 1.5 voxels out in the air, over {@link SEE_BINS}
 * one-voxel steps. Every Gaussian adds its exact share to each step: its peak opacity along the
 * ray, as optical depth, split across the steps by its 1D profile along the ray. The steps are
 * blended front to back in display (sRGB) colour, as the splat renderer blends, so the result is
 * what a probe ray arriving at that face would see, including dark gaps and interiors behind
 * sparse surfaces like foliage. Each ray's colour is then linearized and the ray adds
 * `(linear C, 1 - T)`; the block colour is `ΣC / Σ(1 - T)`, in linear light.
 *
 * Masks are 12 u32 per block: (lo, hi) for each of +x, -x, +y, -y, +z, -z, marking solid voxels
 * whose neighbour in that direction is empty.
 *
 * @returns WGSL shader code
 */
const blockColourWgsl = () => /* wgsl */ `

struct Uniforms {
    voxelResolution: f32,
    maxBlocksPerBatch: u32,
    colourScale: f32
}

struct Gaussian {
    posX: f32, posY: f32, posZ: f32, opacityLogit: f32,
    rotW: f32, rotX: f32, rotY: f32, rotZ: f32,
    scaleX: f32, scaleY: f32, scaleZ: f32,
    extentX: f32, extentY: f32, extentZ: f32,
    _padding0: f32, _padding1: f32
}

struct BatchInfo {
    indexOffset: u32,
    indexCount: u32,
    numBlocksX: u32,
    numBlocksY: u32,
    numBlocksZ: u32,
    blockMinX: f32,
    blockMinY: f32,
    blockMinZ: f32
}

// columns of M = diag(1 / scale) * R^T (world offset -> unit-sphere frame), with the centre in w
struct Splat {
    c0: vec4f,
    c1: vec4f,
    c2: vec4f,
    colour: vec4f
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> allGaussians: array<Gaussian>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> results: array<vec4f>;
@group(0) @binding(4) var<storage, read> batchInfos: array<BatchInfo>;
@group(0) @binding(5) var<storage, read> gaussianColours: array<vec2u>;
@group(0) @binding(6) var<storage, read> blockMasks: array<u32>;

const tileSize = 64u;
const numBins = ${SEE_BINS}u;
var<workgroup> tileSplats: array<Splat, tileSize>;
var<workgroup> partial: array<vec4f, 64>;

fn mortonToXYZ(m: u32) -> vec3u {
    return vec3u(
        (m & 1u) | ((m >> 2u) & 2u),
        ((m >> 1u) & 1u) | ((m >> 3u) & 2u),
        ((m >> 2u) & 1u) | ((m >> 4u) & 2u)
    );
}

fn rotInv(g: Gaussian, v: vec3f) -> vec3f {
    let qxyz = vec3f(-g.rotX, -g.rotY, -g.rotZ);
    let t = 2.0 * cross(qxyz, v);
    return v + g.rotW * t + cross(qxyz, t);
}

fn srgbToLinear(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

// standard normal CDF (erf approximation, max error ~1e-4)
fn phi(x: f32) -> f32 {
    let y = x * 0.70710678;
    let y2 = y * y;
    let e = sqrt(1.0 - exp(-y2 * (1.2732395 + 0.147 * y2) / (1.0 + 0.147 * y2)));
    return 0.5 + 0.5 * select(-e, e, y >= 0.0);
}

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_index) voxelIdx: u32,
    @builtin(workgroup_id) wgId: vec3u
) {
    let batchIdx = wgId.z;
    let flatBlockId = wgId.x;
    let info = batchInfos[batchIdx];
    let totalBlocks = info.numBlocksX * info.numBlocksY * info.numBlocksZ;
    if (flatBlockId >= totalBlocks) { return; }

    let slot = batchIdx * uniforms.maxBlocksPerBatch + flatBlockId;
    let base = slot * 12u;
    var anyFace = 0u;
    for (var i = 0u; i < 12u; i++) { anyFace |= blockMasks[base + i]; }
    if (anyFace == 0u) { return; }

    let blockX = flatBlockId % info.numBlocksX;
    let blockY = (flatBlockId / info.numBlocksX) % info.numBlocksY;
    let blockZ = flatBlockId / (info.numBlocksX * info.numBlocksY);
    let localPos = mortonToXYZ(voxelIdx);
    let vs = uniforms.voxelResolution;
    let blockMin = vec3f(info.blockMinX, info.blockMinY, info.blockMinZ);
    let blockOffset = vec3f(f32(blockX), f32(blockY), f32(blockZ)) * 4.0 * vs;
    let voxelCenter = blockMin + blockOffset + (vec3f(localPos) + 0.5) * vs;
    let bit = localPos.z * 16u + localPos.y * 4u + localPos.x;
    let reach = f32(numBins) * vs;
    let numIndices = info.indexCount;
    let numTiles = (numIndices + tileSize - 1u) / tileSize;

    var acc = vec4f(0.0);
    for (var dir = 0u; dir < 6u; dir++) {
        let lo = blockMasks[base + dir * 2u];
        let hi = blockMasks[base + dir * 2u + 1u];
        if (lo == 0u && hi == 0u) { continue; }
        let word = select(hi, lo, bit < 32u);
        let isLit = ((word >> (bit & 31u)) & 1u) != 0u;
        let axis = dir >> 1u;
        let sgn = select(-1.0, 1.0, (dir & 1u) == 0u);
        let n = vec3f(f32(axis == 0u), f32(axis == 1u), f32(axis == 2u)) * sgn;
        let origin = voxelCenter + n * (1.5 * vs);

        var tau: array<f32, ${SEE_BINS}>;
        var col: array<vec3f, ${SEE_BINS}>;
        for (var tile = 0u; tile < numTiles; tile++) {
            let loadIdx = tile * tileSize + voxelIdx;
            if (loadIdx < numIndices) {
                let gi = indices[info.indexOffset + loadIdx];
                let g = allGaussians[gi];
                let inv = vec3f(exp(-g.scaleX), exp(-g.scaleY), exp(-g.scaleZ));
                let c = gaussianColours[gi];
                tileSplats[voxelIdx] = Splat(
                    vec4f(rotInv(g, vec3f(1.0, 0.0, 0.0)) * inv, g.posX),
                    vec4f(rotInv(g, vec3f(0.0, 1.0, 0.0)) * inv, g.posY),
                    vec4f(rotInv(g, vec3f(0.0, 0.0, 1.0)) * inv, g.posZ),
                    vec4f(unpack2x16unorm(c.x), unpack2x16unorm(c.y)) * uniforms.colourScale
                );
            }
            workgroupBarrier();
            if (isLit) {
                let thisTileSize = min(tileSize, numIndices - tile * tileSize);
                for (var k = 0u; k < thisTileSize; k++) {
                    let s = tileSplats[k];
                    let diff = origin - vec3f(s.c0.w, s.c1.w, s.c2.w);
                    let o = s.c0.xyz * diff.x + s.c1.xyz * diff.y + s.c2.xyz * diff.z;
                    let mc = select(select(s.c2.xyz, s.c1.xyz, axis == 1u), s.c0.xyz, axis == 0u);
                    let d = mc * -sgn;
                    let dd = dot(d, d);
                    let od = dot(o, d);
                    let tc = -od / dd;
                    let q = max(0.0, dot(o, o) - od * od / dd);
                    if (q > 9.0) { continue; }
                    let sd = inverseSqrt(dd);
                    if (tc + 3.0 * sd < 0.0 || tc - 3.0 * sd > reach) { continue; }
                    let a = min(0.99, s.colour.w * exp(-0.5 * q));
                    let L = -log(1.0 - a);
                    let b0 = u32(clamp(floor((tc - 3.0 * sd) / vs), 0.0, f32(numBins - 1u)));
                    let b1 = u32(clamp(floor((tc + 3.0 * sd) / vs), 0.0, f32(numBins - 1u)));
                    var prev = phi((f32(b0) * vs - tc) / sd);
                    for (var b = b0; b <= b1; b++) {
                        let cur = phi((f32(b + 1u) * vs - tc) / sd);
                        let w = L * (cur - prev);
                        prev = cur;
                        tau[b] += w;
                        col[b] += s.colour.xyz * w;
                    }
                }
            }
            workgroupBarrier();
        }
        if (isLit) {
            var T = 1.0;
            var C = vec3f(0.0);
            for (var b = 0u; b < numBins; b++) {
                let tb = tau[b];
                if (tb > 1e-6) {
                    let A = 1.0 - exp(-tb);
                    C += T * A * col[b] / tb;
                    T *= 1.0 - A;
                }
            }
            // colours are sRGB, blended as the renderer does; linearize the ray's colour
            let gathered = 1.0 - T;
            if (gathered > 1e-6) {
                acc += vec4f(srgbToLinear(max(C / gathered, vec3f(0.0))) * gathered, gathered);
            }
        }
    }

    partial[voxelIdx] = acc;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (voxelIdx < s) {
            partial[voxelIdx] += partial[voxelIdx + s];
        }
        workgroupBarrier();
    }
    if (voxelIdx == 0u) {
        results[slot] = partial[0];
    }
}
`;

/**
 * Result of a block colour dispatch: `(Σwr, Σwg, Σwb, Σw)` per block slot, batch-major with
 * `maxBlocksPerBatch` slots per batch.
 *
 * @ignore
 */
type BlockColourResult = {
    sums: Float32Array;
    maxBlocksPerBatch: number;
};

type ColourSlot = {
    indexBuffer: StorageBuffer;
    resultsBuffer: StorageBuffer;
    batchInfoBuffer: StorageBuffer;
    maskBuffer: StorageBuffer;
    compute: Compute;
    sizes: Record<'indexBuffer' | 'resultsBuffer' | 'batchInfoBuffer' | 'maskBuffer', number>;
};

/**
 * GPU see-through colour per block, from the Gaussians already uploaded for voxelization. Adds
 * one buffer of baked Gaussian colours (8 bytes per Gaussian: unorm16 sRGB and opacity) and reuses
 * the voxelization Gaussian buffer and batching.
 *
 * @ignore
 */
class GpuBlockColour {
    private device: GraphicsDevice;
    private shader: Shader;
    private bindGroupFormat: BindGroupFormat;
    private colourBuffer: StorageBuffer;
    private slots: ColourSlot[] = [];
    private blocksPerBatch: number;

    /**
     * @param device - Graphics device (WebGPU).
     * @param voxelization - Voxelization instance whose Gaussians are uploaded.
     * @param gaussianColours - Baked display (sRGB) colour and opacity per Gaussian: two u32 per Gaussian,
     * `pack2x16unorm(r, g)` and `pack2x16unorm(b, opacity)`, each divided by {@link GAUSSIAN_COLOUR_SCALE}.
     * Opacity is linear and may exceed 1 (decimated splats).
     * @param blocksPerBatch - Block slots per batch (the batch region's block count).
     */
    constructor(
        device: GraphicsDevice,
        voxelization: GpuVoxelization,
        gaussianColours: Uint32Array,
        blocksPerBatch: number
    ) {
        this.device = device;
        this.blocksPerBatch = blocksPerBatch;
        const gaussians = voxelization.gaussians;
        if (!gaussians) {
            throw new Error('GpuBlockColour: Gaussians must be uploaded to the voxelization first');
        }

        this.bindGroupFormat = new BindGroupFormat(device, [
            new BindUniformBufferFormat('uniforms', SHADERSTAGE_COMPUTE),
            new BindStorageBufferFormat('allGaussians', SHADERSTAGE_COMPUTE, true),
            new BindStorageBufferFormat('indices', SHADERSTAGE_COMPUTE, true),
            new BindStorageBufferFormat('results', SHADERSTAGE_COMPUTE),
            new BindStorageBufferFormat('batchInfos', SHADERSTAGE_COMPUTE, true),
            new BindStorageBufferFormat('gaussianColours', SHADERSTAGE_COMPUTE, true),
            new BindStorageBufferFormat('blockMasks', SHADERSTAGE_COMPUTE, true)
        ]);
        this.shader = new Shader(device, {
            name: 'voxel-block-colour',
            shaderLanguage: SHADERLANGUAGE_WGSL,
            cshader: blockColourWgsl(),
            // @ts-ignore - computeUniformBufferFormats not in types
            computeUniformBufferFormats: {
                uniforms: new UniformBufferFormat(device, [
                    new UniformFormat('voxelResolution', UNIFORMTYPE_FLOAT),
                    new UniformFormat('maxBlocksPerBatch', UNIFORMTYPE_UINT),
                    new UniformFormat('colourScale', UNIFORMTYPE_FLOAT)
                ])
            },
            // @ts-ignore - computeBindGroupFormat not in types
            computeBindGroupFormat: this.bindGroupFormat
        });

        this.colourBuffer = new StorageBuffer(device, Math.max(16, gaussianColours.byteLength), BUFFERUSAGE_COPY_DST);
        if (gaussianColours.length) {
            this.colourBuffer.write(0, gaussianColours, 0, gaussianColours.length);
        }

        const maxBlocks = blocksPerBatch;
        for (let i = 0; i < GpuVoxelization.NUM_SLOTS; i++) {
            const sizes = {
                indexBuffer: 1024 * 1024 * 4,
                resultsBuffer: 64 * maxBlocks * 16,
                batchInfoBuffer: 64 * 8 * 4,
                maskBuffer: 64 * maxBlocks * MASK_WORDS * 4
            };
            const slot: ColourSlot = {
                indexBuffer: new StorageBuffer(device, sizes.indexBuffer, BUFFERUSAGE_COPY_DST),
                resultsBuffer: new StorageBuffer(device, sizes.resultsBuffer, BUFFERUSAGE_COPY_SRC),
                batchInfoBuffer: new StorageBuffer(device, sizes.batchInfoBuffer, BUFFERUSAGE_COPY_DST),
                maskBuffer: new StorageBuffer(device, sizes.maskBuffer, BUFFERUSAGE_COPY_DST),
                compute: new Compute(device, this.shader, `voxel-block-colour-${i}`),
                sizes
            };
            slot.compute.setParameter('allGaussians', gaussians);
            slot.compute.setParameter('gaussianColours', this.colourBuffer);
            slot.compute.setParameter('indices', slot.indexBuffer);
            slot.compute.setParameter('results', slot.resultsBuffer);
            slot.compute.setParameter('batchInfos', slot.batchInfoBuffer);
            slot.compute.setParameter('blockMasks', slot.maskBuffer);
            this.slots.push(slot);
        }
    }

    private ensure(slot: ColourSlot, key: keyof ColourSlot['sizes'], size: number, usage: number, param: string) {
        if (size <= slot.sizes[key]) return;
        slot[key].destroy();
        slot[key] = new StorageBuffer(this.device, size, usage);
        slot.sizes[key] = size;
        slot.compute.setParameter(param, slot[key]);
    }

    /**
     * Submit a multi-batch colour dispatch. Resolve the returned promise after preparing the next
     * dispatch on the other slot, as with voxelization.
     *
     * @param slotIndex - Dispatch slot (0 or 1).
     * @param indices - Concatenated Gaussian indices for all batches.
     * @param totalIndices - Number of valid indices.
     * @param batches - Per-batch index range, origin and size.
     * @param masks - 12 u32 of exposed-face bits per block slot (`blocksPerBatch` per batch); zero
     * skips the block.
     * @param voxelResolution - Voxel size in world units.
     * @returns Promise of the per-block colour sums.
     */
    submit(
        slotIndex: number,
        indices: Uint32Array,
        totalIndices: number,
        batches: BatchSpec[],
        masks: Uint32Array,
        voxelResolution: number
    ): Promise<BlockColourResult> {
        const slot = this.slots[slotIndex];
        const maxBlocks = this.blocksPerBatch;
        const numBatches = batches.length;
        if (numBatches === 0) {
            return Promise.resolve({ sums: new Float32Array(0), maxBlocksPerBatch: maxBlocks });
        }

        this.ensure(slot, 'indexBuffer', totalIndices * 4, BUFFERUSAGE_COPY_DST, 'indices');
        this.ensure(slot, 'resultsBuffer', numBatches * maxBlocks * 16, BUFFERUSAGE_COPY_SRC, 'results');
        this.ensure(slot, 'batchInfoBuffer', numBatches * 32, BUFFERUSAGE_COPY_DST, 'batchInfos');
        this.ensure(slot, 'maskBuffer', numBatches * maxBlocks * MASK_WORDS * 4, BUFFERUSAGE_COPY_DST, 'blockMasks');

        slot.indexBuffer.write(0, indices, 0, totalIndices);
        slot.maskBuffer.write(0, masks, 0, numBatches * maxBlocks * MASK_WORDS);

        const infoF32 = new Float32Array(numBatches * 8);
        const infoU32 = new Uint32Array(infoF32.buffer);
        for (let i = 0; i < numBatches; i++) {
            const b = batches[i];
            infoU32[i * 8] = b.indexOffset;
            infoU32[i * 8 + 1] = b.indexCount;
            infoU32[i * 8 + 2] = b.numBlocksX;
            infoU32[i * 8 + 3] = b.numBlocksY;
            infoU32[i * 8 + 4] = b.numBlocksZ;
            infoF32[i * 8 + 5] = b.blockMin.x;
            infoF32[i * 8 + 6] = b.blockMin.y;
            infoF32[i * 8 + 7] = b.blockMin.z;
        }
        slot.batchInfoBuffer.write(0, infoU32, 0, numBatches * 8);

        slot.compute.setParameter('voxelResolution', voxelResolution);
        slot.compute.setParameter('maxBlocksPerBatch', maxBlocks);
        slot.compute.setParameter('colourScale', GAUSSIAN_COLOUR_SCALE);
        slot.compute.setupDispatch(maxBlocks, 1, numBatches);
        this.device.computeDispatch([slot.compute], `voxel-block-colour-${slotIndex}`);

        const floats = numBatches * maxBlocks * 4;
        return slot.resultsBuffer.read(0, floats * 4, null, true).then((data: Uint8Array) => ({
            sums: new Float32Array(data.buffer, data.byteOffset, floats),
            maxBlocksPerBatch: maxBlocks
        }));
    }

    /**
     * Release GPU resources (the shared Gaussian buffer stays with the voxelization).
     */
    destroy(): void {
        this.colourBuffer.destroy();
        for (const slot of this.slots) {
            slot.indexBuffer.destroy();
            slot.resultsBuffer.destroy();
            slot.batchInfoBuffer.destroy();
            slot.maskBuffer.destroy();
            slot.compute.destroy();
        }
        this.shader.destroy();
        this.bindGroupFormat.destroy();
    }
}

export { GpuBlockColour, GAUSSIAN_COLOUR_SCALE, SEE_BINS, type BlockColourResult };
