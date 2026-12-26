# Voxel format

The voxel format stores a scene's solid space as a sparse octree of 4×4×4 voxel blocks, for collision, navigation and lighting. splat-transform writes it; the PlayCanvas engine (`VoxelOccupancy`) and the SuperSplat viewer (`VoxelCollision`) read it. This document specifies version 2.0 and describes the legacy version 1.1. The reference decoder is `readVoxel` in splat-transform (`src/lib/readers/read-voxel.ts`), and `fixtures/` holds conformance files.

All multi-byte values are little-endian.

## Files

A voxel file is a pair:

- `<name>.voxel.json`: the metadata (UTF-8 JSON).
- `<name>.voxel.bin`: the binary payload.

A v2 file may also have `<name>.voxel.light.bin`, the [lighting](#lighting) payload, when its metadata has a `lighting` object. Clients that only need collision never fetch it.

The metadata does not name the binary. Readers find it by replacing the `.voxel.json` suffix with `.voxel.bin` (and `.voxel.light.bin`), so all can be fetched at the same time. Loading APIs may also accept an explicit binary URL, for hosts with content-hashed or signed URLs. Readers must check that the binary's size equals `binByteLength` before decoding, so a mismatched pair fails instead of being decoded with the wrong counts.

### Bundle

`<name>.voxel` is an optional bundle: a zip archive holding `<name>.voxel.json`, `<name>.voxel.bin` and, when the file has lighting, `<name>.voxel.light.bin`.

- Entries are stored (compression method 0). Readers may also accept deflated entries.
- Each entry's data starts on a 4-byte boundary within the archive. Writers pad the local file header's extra field to get there, using extra field id `0xD935` (as Android's zipalign does). Readers may then view the data in place as typed arrays without copying, but must fall back to copying when the offset isn't aligned.
- Bundles are always version 2 or later.

### Compression

The format itself doesn't use generic compression. Hosts should serve `.voxel.json`, `.voxel.bin` and `.voxel` with HTTP `Content-Encoding` (brotli preferred), which browsers decode off the main thread. Many CDNs choose what to compress by `Content-Type` and skip `application/octet-stream`, so this may need configuring.

## Grid

The grid is a box of `blocks = [nbx, nby, nbz]` blocks, each 4×4×4 voxels of edge `voxelSize`. Its minimum corner in world space is `originBlock * 4 * voxelSize` (componentwise; `originBlock` is in blocks and may be negative).

- **Block coordinates** `(bx, by, bz)` run from 0 to `blocks - 1` relative to `originBlock`.
- **Voxel coordinates** `(x, y, z)` run from 0 to `4 * blocks - 1`. A voxel's block is `(x >> 2, y >> 2, z >> 2)`.
- **Within a block**, voxel `(x & 3, y & 3, z & 3)` is bit `(z & 3) * 16 + (y & 3) * 4 + (x & 3)` of the block's 64-bit mask. Bits 0-31 are the `lo` word and bits 32-63 the `hi` word.

### Frame

`frame` names the space the grid is in. The only value is `"playcanvas"`: PlayCanvas engine space, right-handed with +Y up, which is the space a splat entity with the usual 180° rotation about Z renders in. Readers reject frame names they don't know.

### Outside the grid

`outside` says what readers assume for any point outside the grid box (including the part of the octree's cube beyond `blocks`):

- `"empty"`: outside is free space.
- `"solid"`: outside is solid. Writers only use this when the exterior has been filled, so the grid encloses everything navigable.

Writers keep at least one solid block of margin around the navigable region either way, so a reader that ignores the field still behaves correctly in practice.

## Octree

The octree covers a cube of `2^treeDepth` blocks per axis from the grid's minimum corner, where `treeDepth` is the smallest integer `d >= 1` with `2^d >= max(nbx, nby, nbz)`. Readers derive it; it isn't stored.

A node at cell level `c` covers `2^c` blocks per axis; the root is at level `treeDepth` and blocks are at level 0. A node is one of:

- **Empty**: no node is stored; the parent's child mask has the octant's bit clear.
- **Solid**: every voxel it covers is solid. A solid node can be at any level, including the root.
- **Mixed leaf**: a block (level 0) with some voxels solid, stored as a 64-bit mask.
- **Interior**: a node above block level with at least one non-empty child.

Children are indexed by octant `(zbit << 2) | (ybit << 1) | xbit`, where for a node at level `c` the bits of block `(bx, by, bz)` are `(bx >> (c - 1)) & 1` and so on. A node's present children are stored in ascending octant order.

### In-memory layout

Readers rebuild the same arrays for every version:

- `nodes`: one u32 per node in breadth-first order, root first. An interior node is `(childMask << 24) | firstChild`, where `firstChild` is the index of its first present child in `nodes`; the child for octant `o` is at `firstChild + popcount(childMask & ((1 << o) - 1))`. A solid node is `0xFF000000`. A mixed leaf is its index into `leafData` (childMask 0).
- `leafData`: a `lo, hi` u32 pair per mixed leaf.

To test a voxel: return `outside` if it's outside the grid; return empty if `nodes` is empty; otherwise walk from the root, at each level taking the child for the voxel's block, until reaching a solid node (solid), a missing child (empty), or a mixed leaf (test the voxel's bit).

The 24-bit `firstChild` limits a tree to 16,777,216 nodes in memory. The v2 file doesn't store offsets, so the limit isn't part of the file.

## Version 2.0

### Metadata

| Field | Type | Meaning |
|---|---|---|
| `version` | string | `"2.0"`. See [Versioning](#versioning). |
| `asset.generator` | string | Tool that wrote the file. |
| `frame` | string | `"playcanvas"`. |
| `outside` | string | `"empty"` or `"solid"`. |
| `voxelSize` | number | Voxel edge length in world units. |
| `originBlock` | int[3] | Grid minimum corner in blocks. |
| `blocks` | int[3] | Grid size in blocks, each at least 1. |
| `root` | string | `"empty"`, `"solid"` or `"interior"`. |
| `numInteriorNodes` | int | Interior nodes (2 bytes each in the binary). |
| `numMixedLeaves` | int | Mixed leaves (8 bytes each in the binary). |
| `numNodes` | int | Length of the rebuilt `nodes` array. |
| `binByteLength` | int | Size of `.voxel.bin` in bytes. |
| `lighting` | object | Optional. Present when the file has lighting data in `.voxel.light.bin`; see [Lighting](#lighting). |
| `generation` | object | Optional. Settings the voxels were generated with: `opacityCutoff`, `exteriorFill` (`{ radius }` or null), `floorFill` (`{ dilation }` or null), `carve` (`{ height, radius }` or null), and `seed` (`[x, y, z]` in the file's frame, or null when no fill or carve used it). |
| `source` | object | Optional. The splat the voxels came from: `count` (Gaussians) and `bounds` (`{ min, max }`, 3-sigma extents in the file's frame). |

`voxel-v2.schema.json` is a JSON schema for this metadata.

### Binary

```
leaf masks   numMixedLeaves × (u32 lo, u32 hi)
topology     numInteriorNodes × (u8 childMask, u8 solidMask)
```

`binByteLength = numMixedLeaves * 8 + numInteriorNodes * 2`. The leaf masks come first so they start at byte 0 and stay 4-byte aligned without padding.

- **Topology**: one entry per interior node in breadth-first order (the order of interior nodes in `nodes`). `childMask` has a bit per present child; `solidMask` marks which of those children are solid, and must be a subset of `childMask`. A present, non-solid child is a mixed leaf when it is at block level (its parent is at level 1) and an interior node otherwise.
- **Leaf masks**: one pair per mixed leaf, in the order the leaves appear in `nodes`. This is identical to the v1.1 `leafData`.

For `root: "empty"` and `root: "solid"` the binary is empty; `nodes` is `[]` or `[0xFF000000]` respectively.

### Decoding

Rebuild `nodes` in one pass over the topology; `leafData` is the leaf mask section as-is.

```js
const nodes = new Uint32Array(numNodes);
const pos = new Uint32Array(numInteriorNodes);   // node index of each interior node
const level = new Uint8Array(numInteriorNodes);  // its cell level
level[0] = treeDepth;
let interior = 1, next = 1, leaf = 0;
for (let k = 0; k < numInteriorNodes; k++) {
    const childMask = topology[2 * k], solidMask = topology[2 * k + 1];
    nodes[pos[k]] = ((childMask << 24) | next) >>> 0;
    for (let o = 0; o < 8; o++) {
        if (!(childMask & (1 << o))) continue;
        const p = next++;
        if (solidMask & (1 << o)) nodes[p] = 0xff000000;      // solid
        else if (level[k] === 1) nodes[p] = leaf++;           // mixed leaf
        else { pos[interior] = p; level[interior++] = level[k] - 1; }
    }
}
// valid files end with next === numNodes, leaf === numMixedLeaves, interior === numInteriorNodes
```

## Lighting

Optional data for lighting dynamic objects that move through the scene: a second octree (the lighting voxels), a colour for every block a ray can hit, and an optional distant map. It's in `<name>.voxel.light.bin`, found by the same naming convention as the binary (and the same entry name in a bundle), and present only when the metadata has a `lighting` object. Clients never probe for the file.

The lighting voxels are separate from the collision voxels because collision is shaped for a character (filled, carved, closed off), while lighting needs the surfaces light actually reaches. They share the collision grid's `voxelSize` and block lattice but have their own grid box, and outside that box is always empty. A lighting ray stops at the first solid lighting voxel and takes that block's colour. A ray that leaves the grid reads the distant map, and the client's own sky where the map is uncovered.

| Field | Type | Meaning |
|---|---|---|
| `lighting.originBlock` | int[3] | Lighting grid minimum corner in blocks (of the collision grid's size). |
| `lighting.blocks` | int[3] | Lighting grid size in blocks, each at least 1. |
| `lighting.root` | string | `"empty"`, `"solid"` or `"interior"`. |
| `lighting.numInteriorNodes` | int | Interior nodes in the lighting octree. |
| `lighting.numMixedLeaves` | int | Mixed leaves in the lighting octree. |
| `lighting.numNodes` | int | Length of the rebuilt lighting `nodes` array. |
| `lighting.color` | object | `{ codec: "rgbp", count }`: the colour codec and the number of coloured blocks. |
| `lighting.distant` | object or null | `{ codec: "rgbp", mapping: "octahedral", size }`, or null when there's no distant map. |
| `lighting.byteLength` | int | Size of `.voxel.light.bin` in bytes. |

### Lighting binary

```
leaf masks   numMixedLeaves × (u32 lo, u32 hi)
topology     numInteriorNodes × (u8 childMask, u8 solidMask)
padding      0-3 zero bytes, to a 4-byte boundary
colours      color.count × (u8 r, u8 g, u8 b, u8 p)
distant map  distant.size² × (u8 r, u8 g, u8 b, u8 p), only when distant isn't null
keys         color.count × LEB128 varint: each key minus the previous one (the first minus 0)
```

- **The lighting octree** is encoded and decoded exactly like the collision octree ([Binary](#binary), [Decoding](#decoding)), with its tree depth derived from `lighting.blocks`.
- **Keys** are block indices local to the lighting grid, `bx + nbx * (by + nby * bz)` with `[nbx, nby, nbz] = lighting.blocks`, strictly increasing, and fit in a u32 (a lighting grid has at most 2^32 blocks). Colour `i` belongs to key `i`. Readers typically expand the keys to a `Uint32Array` at load. They come last because they're the only variable-length section, so every other section's offset follows from the counts.
- **Every block a ray can hit is coloured:** every mixed leaf, and every solid block with a face neighbour that isn't solid (neighbours outside the lighting grid are empty). A solid node above block level covers several blocks, and each of its exposed blocks has its own key.
- **There is no alpha:** coverage is derivable from the leaf masks.

### RGBP

Colours and distant map texels use PlayCanvas RGBP, as the engine's `decodeRGBP` reads it: gamma-2 colour divided by a shared multiplier between 1 and 8, which is stored in `p`. A texel decodes to linear RGB as

```
linear = (rgb / 255 * (8 - 7 * p / 255))²
```

so values up to 64 are representable. Writers encode with `gamma = sqrt(linear)`, `m = clamp(max(gamma), 1, 8)`, `p = floor((1 - (m - 1) / 7) * 255)` and `rgb = min(255, round(gamma / (8 - 7 * p / 255) * 255))`. Rounding `p` down keeps the stored multiplier at or above the brightest channel; the engine's `encodeRGBP` rounds it up, which clips the brightest channel by up to one multiplier step.

### Distant map

The distant map holds what lies outside the lighting grid (far scenery, sky content in the splat), seen from the centre of the lighting grid, as a `size × size` octahedral map. Texel `(i, j)` is at byte `(j * size + i) * 4` of the section, and its centre is at `u = (i + 0.5) / size`, `v = (j + 0.5) / size`. A map coordinate `(u, v)` is the direction:

```js
let x = 2 * u - 1, z = 2 * v - 1;
const y = 1 - Math.abs(x) - Math.abs(z);
if (y < 0) [x, z] = [(1 - Math.abs(z)) * (x >= 0 ? 1 : -1), (1 - Math.abs(x)) * (z >= 0 ? 1 : -1)];
// direction = normalize(x, y, z), in the file's frame (+Y up)
```

So the upper hemisphere is the inner diamond and the lower hemisphere folds into the corners. A texel whose four bytes are all zero is **uncovered**: the client shows its own sky there, so the sky can change without regenerating the file. The encoding never produces all zeros for a real colour (black encodes as `0, 0, 0, 255`), so covered and uncovered can't be confused. Coverage is yes/no per texel, so clients that filter the map should treat uncovered texels separately rather than blending them as black.

### Generation (non-normative)

How a writer derives the lighting isn't specified. splat-transform builds the lighting voxels from the voxelization before any fill or carve, clipped to the collision grid's box (where dynamic objects can go) and cropped to what's occupied. A block's colour is what rays entering its exposed voxel faces see, blending the Gaussians along each ray front to back as the splat renderer does and averaging the rays in linear light. Blocks no Gaussian weight reached take the colour of their nearest coloured neighbours. The distant map is rendered from the Gaussians whose centres lie outside the lighting grid; when the CLI's filter-cluster removed distant content, the map is rendered from the scene before that filter, so the removed content still lights the scene.

## Versioning

`version` is `"major.minor"`; readers split it on `.` and parse both parts as integers (never as a float, since `"2.10"` is newer than `"2.9"`).

- Readers reject a major version they don't know.
- Within a known major, readers ignore unknown metadata fields and unknown files in a bundle.
- A minor version may only add optional fields or files. Anything that changes the meaning of existing data is a new major version.

## Version 1.1 (legacy)

Readers should keep reading 1.1, since published scenes can't always be regenerated. Version 1.0 used a different frame and is not described here.

Metadata: `version: "1.1"`, `asset`, `gridBounds` (`{ min, max }` in world units, block-aligned), `sceneBounds`, `voxelResolution` (the voxel size), `leafSize` (always 4), `treeDepth`, `numInteriorNodes`, `numMixedLeaves`, `nodeCount` and `leafDataCount`.

Binary: the in-memory `nodes` array (`nodeCount` u32s) followed by `leafData` (`leafDataCount` u32s). Outside the grid is empty. The grid's `originBlock` and `blocks` are `round(gridBounds.min / (4 * voxelResolution))` and `round((gridBounds.max - gridBounds.min) / (4 * voxelResolution))`.

## Fixtures

`fixtures/` holds conformance files generated by `fixtures/generate.mjs` from block definitions. Each `<name>.expected.json` lists the files, the grid (`voxelSize`, `originBlock`, `blocks`, `outside`) and every solid voxel in grid-local voxel coordinates, computed from the definition rather than from a decoder. A reader passes a fixture when, for every voxel in the grid and one voxel beyond each face, its solidity matches the list (and `outside` beyond the grid). For a fixture with lighting, the same holds for the lighting grid (with outside empty), and the colour and texel bytes match.

| Fixture | Covers |
|---|---|
| `empty` | Empty root, zero-byte binary. |
| `solid-root` | Solid root, zero-byte binary. |
| `single-mixed` | One mixed block at a negative origin. |
| `two-level` | Depth 3: solid slab, a collapsed solid node, mixed blocks with distinct masks. |
| `outside-solid` | A closed room with `outside: "solid"`. |
| `two-level-bundle` | The `two-level` tree as a `.voxel` bundle with aligned entries. |
| `two-level-v1` | The `two-level` tree as a legacy v1.1 pair. |
| `lighting` | The `outside-solid` room plus a `.voxel.light.bin`: lighting voxels on their own grid (including a collapsed solid node), RGBP colours for every block a ray can hit (one above 1), and a 4×4 distant map with covered, black and uncovered texels. Its expected file also lists the lighting grid's solid voxels, each colour and each distant texel with its direction. |
