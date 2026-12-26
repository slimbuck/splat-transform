import { Vec3 } from 'playcanvas';
import type { GraphicsDevice } from 'playcanvas';

import type { ChunkDataPool, ChunkSource } from '../chunk';
import { computeWriteTransform } from '../data-table';
import type { Bounds } from '../data-table';
import { filterSource } from '../ops';
import { buildCameraBasis, SceneRenderer } from '../render';
import type { RenderCamera } from '../render';
import { logger, Transform } from '../utils';

import { encodeRGBP } from './block-colour';

/** Equirect render size the octahedral map is resampled from (width = 2 × height). */
const RENDER_HEIGHT = 256;

/** Subsamples per texel along each axis. */
const SUPERSAMPLE = 4;

/**
 * Direction for a point of the octahedral map: `u`, `v` in [0, 1] across the map, `u` along
 * world x and `v` along world z. The upper hemisphere (y >= 0) is the inner diamond.
 *
 * @param u - Horizontal map coordinate.
 * @param v - Vertical map coordinate.
 * @param out - Receives the unit direction.
 * @returns `out`.
 * @ignore
 */
const octDecode = (u: number, v: number, out: Vec3): Vec3 => {
    let x = u * 2 - 1;
    let z = v * 2 - 1;
    const y = 1 - Math.abs(x) - Math.abs(z);
    if (y < 0) {
        const fx = (1 - Math.abs(z)) * (x >= 0 ? 1 : -1);
        const fz = (1 - Math.abs(x)) * (z >= 0 ? 1 : -1);
        x = fx;
        z = fz;
    }
    return out.set(x, y, z).normalize();
};

/**
 * Map coordinates of a direction on the octahedral map (inverse of {@link octDecode}).
 *
 * @param x - Direction x.
 * @param y - Direction y.
 * @param z - Direction z.
 * @returns `[u, v]` in [0, 1].
 * @ignore
 */
const octEncode = (x: number, y: number, z: number): [number, number] => {
    const l1 = Math.abs(x) + Math.abs(y) + Math.abs(z);
    let px = x / l1;
    let pz = z / l1;
    if (y < 0) {
        const fx = (1 - Math.abs(pz)) * (px >= 0 ? 1 : -1);
        const fz = (1 - Math.abs(px)) * (pz >= 0 ? 1 : -1);
        px = fx;
        pz = fz;
    }
    return [px * 0.5 + 0.5, pz * 0.5 + 0.5];
};

const srgbToLinear = (c: number): number => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);

/**
 * Render the distant map of a lighting grid: the Gaussians whose centres lie outside the grid,
 * seen from its centre, as a `size × size` octahedral map of RGBP texels. A texel is covered
 * when at least half its solid angle is covered by splats; uncovered texels are all zero, so a
 * client shows its own sky there.
 *
 * @param source - The splat to take the distant Gaussians from.
 * @param pool - Chunk pool.
 * @param device - Graphics device for rendering.
 * @param lightBounds - Lighting grid bounds in engine space.
 * @param size - Map size in texels per side.
 * @returns The map bytes (`size² × 4`, rows along z), or null when no Gaussian lies outside.
 * @ignore
 */
const renderDistantMap = async (
    source: ChunkSource,
    pool: ChunkDataPool,
    device: GraphicsDevice,
    lightBounds: Bounds,
    size: number
): Promise<Uint8Array | null> => {
    const { meta } = source;
    const delta = computeWriteTransform(meta.transform, Transform.IDENTITY);
    const { min, max } = lightBounds;

    // rows whose engine-space centre is outside the lighting grid
    let kept = new Uint32Array(1 << 16);
    let numKept = 0;
    const p = new Vec3();
    const n = meta.lodCounts[0];
    for (let c = 0; c < (meta.numChunks[0] ?? 0); c++) {
        const count = Math.min(meta.chunkSize, n - c * meta.chunkSize);
        const position = pool.acquire('position', meta.layouts.position!, count);
        try {
            await source.read({ chunkIndex: c, lod: 0, position });
            const f = new Float32Array(position.data);
            const sw = position.stride >>> 2;
            for (let i = 0; i < count; i++) {
                p.set(f[i * sw], f[i * sw + 1], f[i * sw + 2]);
                if (delta) delta.transformPoint(p, p);
                if (p.x >= min.x && p.y >= min.y && p.z >= min.z && p.x <= max.x && p.y <= max.y && p.z <= max.z) {
                    continue;
                }
                if (numKept === kept.length) {
                    const grown = new Uint32Array(kept.length * 2);
                    grown.set(kept);
                    kept = grown;
                }
                kept[numKept++] = c * meta.chunkSize + i;
            }
        } finally {
            position.release();
        }
    }
    if (numKept === 0) return null;
    logger.info(`distant map: ${numKept} Gaussians outside the lighting grid`);

    const W = RENDER_HEIGHT * 2;
    const H = RENDER_HEIGHT;
    const outside = filterSource(source, kept.slice(0, numKept), pool);
    const renderer = new SceneRenderer(device, outside, pool, {
        projection: 'equirect',
        width: W,
        height: H,
        background: { r: 0, g: 0, b: 0, a: 0 }
    });

    // camera at the grid centre, in the source's own space
    const toData = delta ? delta.clone().invert() : null;
    const camera: RenderCamera = {
        projection: 'equirect',
        position: new Vec3((min.x + max.x) / 2, (min.y + max.y) / 2, (min.z + max.z) / 2),
        target: new Vec3((min.x + max.x) / 2, (min.y + max.y) / 2, (min.z + max.z) / 2 + 1),
        up: new Vec3(0, 1, 0),
        fovY: 1,
        width: W,
        height: H,
        near: 0.05
    };
    if (toData) {
        toData.transformPoint(camera.position, camera.position);
        toData.transformPoint(camera.target, camera.target);
        toData.rotation.transformVector(camera.up, camera.up);
        camera.near *= toData.scale;
    }

    let pixels: Uint8Array;
    try {
        await renderer.upload();
        pixels = await renderer.render(camera);
    } finally {
        renderer.destroy();
        await outside.close();
    }

    // engine direction -> camera-local (right, down, forward)
    const basis = buildCameraBasis(camera);
    const m = new Float32Array(9);
    const e = new Vec3();
    for (let a = 0; a < 3; a++) {
        e.set(a === 0 ? 1 : 0, a === 1 ? 1 : 0, a === 2 ? 1 : 0);
        if (toData) toData.rotation.transformVector(e, e);
        m[a] = basis.right.dot(e);
        m[3 + a] = basis.down.dot(e);
        m[6 + a] = basis.forward.dot(e);
    }

    const out = new Uint8Array(size * size * 4);
    const d = new Vec3();
    let covered = 0;
    for (let ty = 0; ty < size; ty++) {
        for (let tx = 0; tx < size; tx++) {
            let r = 0,
                g = 0,
                b = 0,
                alpha = 0;
            for (let sy = 0; sy < SUPERSAMPLE; sy++) {
                for (let sx = 0; sx < SUPERSAMPLE; sx++) {
                    octDecode((tx + (sx + 0.5) / SUPERSAMPLE) / size, (ty + (sy + 0.5) / SUPERSAMPLE) / size, d);
                    const cx = m[0] * d.x + m[1] * d.y + m[2] * d.z;
                    const cy = m[3] * d.x + m[4] * d.y + m[5] * d.z;
                    const cz = m[6] * d.x + m[7] * d.y + m[8] * d.z;
                    const lat = Math.asin(Math.max(-1, Math.min(1, cy)));
                    const lon = Math.atan2(cx, cz);
                    const px = Math.min(W - 1, Math.floor((lon / (2 * Math.PI) + 0.5) * W));
                    const py = Math.min(H - 1, Math.floor((lat / Math.PI + 0.5) * H));
                    const i = (py * W + px) * 4;
                    const a = pixels[i + 3] / 255;
                    if (a > 0) {
                        // the renderer composites in sRGB over the transparent background
                        r += srgbToLinear(Math.min(1, pixels[i] / 255 / a)) * a;
                        g += srgbToLinear(Math.min(1, pixels[i + 1] / 255 / a)) * a;
                        b += srgbToLinear(Math.min(1, pixels[i + 2] / 255 / a)) * a;
                        alpha += a;
                    }
                }
            }
            if (alpha < (SUPERSAMPLE * SUPERSAMPLE) / 2) continue;
            encodeRGBP(r / alpha, g / alpha, b / alpha, out, (ty * size + tx) * 4);
            covered++;
        }
    }
    logger.info(`distant map: ${covered} of ${size * size} texels covered`);
    return out;
};

export { renderDistantMap, octDecode, octEncode };
