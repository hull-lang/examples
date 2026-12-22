// Static GPU geometry assets for Helm & Hull: validated Mega-Buffer upload into
// the typed `MeshVerts` gpu hull table + static indexed ocean grid index buffer.

import {
  findMeshDescriptor,
  parseMegaBufManifest,
  validateMegaBuf,
  type MegaBufManifest,
  type MegaBufMeshDesc,
} from "@hull-lang/engine/core/mesh/codec";
import { GPU_TABLES, STRUCT_SIZES } from "./ships.hull?render";

const BUF_COPY_DST = 0x0008;
const BUF_INDEX = 0x0010;
const BUF_STORAGE = 0x0080;

// Largest ship class scale (1.14), sail billow, and one tick of motion on top of baked bounds.
const SHIP_CULL_SCALE = 1.35;

export const OCEAN_GRID_RES = 148;
export const OCEAN_VERTEX_COUNT = (OCEAN_GRID_RES + 1) * (OCEAN_GRID_RES + 1);
export const OCEAN_INDEX_COUNT = OCEAN_GRID_RES * OCEAN_GRID_RES * 6;
export const OCEAN_GRID_EXTENT = 460;

// Exact canonical offsets inside `MeshVertsSlab` (verified against `STRUCT_SIZES.MeshVertsSlab`).
const MESH_VERTS_CAPACITY = GPU_TABLES.MeshVerts.capacity;
const MESH_COL_BYTES = MESH_VERTS_CAPACITY * 16;
const MESH_NORM_OFFSET = 65552;
const MESH_POS_OFFSET = MESH_NORM_OFFSET + MESH_COL_BYTES;
const MESH_UVC_OFFSET = MESH_POS_OFFSET + MESH_COL_BYTES;
const MESH_EXPECTED_BYTES = MESH_UVC_OFFSET + MESH_COL_BYTES + 16;

export interface SceneMeshSet {
  readonly hull: MegaBufMeshDesc;
  readonly mast: MegaBufMeshDesc;
  readonly sail: MegaBufMeshDesc;
  readonly ball: MegaBufMeshDesc;
  readonly rock: MegaBufMeshDesc;
  readonly plank: MegaBufMeshDesc;
  readonly crate: MegaBufMeshDesc;
  readonly barrel: MegaBufMeshDesc;
  readonly shipCullRadius: number;
  // Exact 8 draw slots: 0=hull, 1=mast, 2=ball, 3=rock, 4=plank, 5=crate, 6=barrel, 7=sail
  readonly bySlot: readonly [
    MegaBufMeshDesc,
    MegaBufMeshDesc,
    MegaBufMeshDesc,
    MegaBufMeshDesc,
    MegaBufMeshDesc,
    MegaBufMeshDesc,
    MegaBufMeshDesc,
    MegaBufMeshDesc,
  ];
}

export interface SceneGpuAssets {
  readonly manifest: MegaBufManifest;
  readonly meshes: SceneMeshSet;
  readonly meshVertsBuffer: GPUBuffer;
  readonly meshIndexBuffer: GPUBuffer;
  readonly oceanIndexBuffer: GPUBuffer;
  readonly oceanIndexCount: number;
  readonly disposed: boolean;
  dispose(): void;
}

function requireMesh(manifest: MegaBufManifest, name: string): MegaBufMeshDesc {
  const desc = findMeshDescriptor(manifest, name);
  if (!desc) {
    throw new Error(`MegaBuf manifest missing required mesh "${name}"`);
  }
  return desc;
}

function resolveMeshSet(manifest: MegaBufManifest): SceneMeshSet {
  const hull = requireMesh(manifest, "ship_hull");
  const mast = requireMesh(manifest, "ship_mast");
  const sail = requireMesh(manifest, "ship_sail");
  const ball = requireMesh(manifest, "cannonball");
  const rock = requireMesh(manifest, "sea_rock");
  const plank = requireMesh(manifest, "debris_plank");
  const crate = requireMesh(manifest, "debris_crate");
  const barrel = requireMesh(manifest, "debris_barrel");
  const shipCullRadius =
    Math.max(hull.boundsRadius, mast.boundsRadius, sail.boundsRadius) * SHIP_CULL_SCALE;
  return {
    hull,
    mast,
    sail,
    ball,
    rock,
    plank,
    crate,
    barrel,
    shipCullRadius,
    bySlot: [hull, mast, ball, rock, plank, crate, barrel, sail],
  };
}

function buildOceanGridIndices(gridRes: number): Uint32Array<ArrayBuffer> {
  const stride = gridRes + 1;
  const indices = new Uint32Array(gridRes * gridRes * 6);
  let cursor = 0;
  for (let z = 0; z < gridRes; z++) {
    const row = z * stride;
    const nextRow = row + stride;
    for (let x = 0; x < gridRes; x++) {
      const i0 = row + x;
      const i1 = i0 + 1;
      const i2 = nextRow + x;
      const i3 = i2 + 1;
      indices[cursor] = i0;
      indices[cursor + 1] = i2;
      indices[cursor + 2] = i1;
      indices[cursor + 3] = i1;
      indices[cursor + 4] = i2;
      indices[cursor + 5] = i3;
      cursor += 6;
    }
  }
  return indices;
}

function writeMegaSection(
  queue: GPUQueue,
  dstBuffer: GPUBuffer,
  dstOffset: number,
  bytes: Uint8Array,
  srcOffset: number,
  byteLength: number,
): void {
  if (byteLength <= 0) return;
  queue.writeBuffer(dstBuffer, dstOffset, bytes.buffer, bytes.byteOffset + srcOffset, byteLength);
}

/**
 * Validates the Mega-Buffer manifest & binary up front, then transactionally allocates
 * and populates `MeshVerts`, the mesh index buffer, and the static indexed ocean grid buffer.
 */
export function createSceneGpuAssets(
  device: GPUDevice,
  rawManifest: unknown,
  megaBufBytes: ArrayBuffer | Uint8Array,
): SceneGpuAssets {
  if (STRUCT_SIZES.MeshVertsSlab !== MESH_EXPECTED_BYTES) {
    throw new Error(
      `MeshVertsSlab size mismatch: shader=${STRUCT_SIZES.MeshVertsSlab}, expected=${MESH_EXPECTED_BYTES}`,
    );
  }

  const manifest = parseMegaBufManifest(rawManifest);
  validateMegaBuf(manifest, megaBufBytes);
  if (manifest.totalVertices > MESH_VERTS_CAPACITY) {
    throw new Error(
      `MegaBuf totalVertices=${manifest.totalVertices} exceeds MeshVerts capacity ${MESH_VERTS_CAPACITY}`,
    );
  }
  const meshes = resolveMeshSet(manifest);
  const bytes = megaBufBytes instanceof Uint8Array ? megaBufBytes : new Uint8Array(megaBufBytes);
  const oceanIndices = buildOceanGridIndices(OCEAN_GRID_RES);
  const { positions, normals, uvsColors, indices } = manifest.sections;

  const owned: GPUBuffer[] = [];
  let meshVertsBuffer: GPUBuffer;
  let meshIndexBuffer: GPUBuffer;
  let oceanIndexBuffer: GPUBuffer;

  try {
    meshVertsBuffer = device.createBuffer({
      label: "helm-mesh-verts",
      size: STRUCT_SIZES.MeshVertsSlab,
      usage: BUF_STORAGE | BUF_COPY_DST,
    });
    owned.push(meshVertsBuffer);

    meshIndexBuffer = device.createBuffer({
      label: "helm-mesh-indices",
      size: Math.max(4, indices.byteLength),
      usage: BUF_INDEX | BUF_COPY_DST,
    });
    owned.push(meshIndexBuffer);

    oceanIndexBuffer = device.createBuffer({
      label: "helm-ocean-indices",
      size: oceanIndices.byteLength,
      usage: BUF_INDEX | BUF_COPY_DST,
    });
    owned.push(oceanIndexBuffer);

    const header = new Uint32Array([manifest.totalVertices >>> 0, 0]);
    device.queue.writeBuffer(meshVertsBuffer, 0, header.buffer, header.byteOffset, header.byteLength);
    writeMegaSection(device.queue, meshVertsBuffer, MESH_NORM_OFFSET, bytes, normals.byteOffset, normals.byteLength);
    writeMegaSection(device.queue, meshVertsBuffer, MESH_POS_OFFSET, bytes, positions.byteOffset, positions.byteLength);
    writeMegaSection(device.queue, meshVertsBuffer, MESH_UVC_OFFSET, bytes, uvsColors.byteOffset, uvsColors.byteLength);
    writeMegaSection(device.queue, meshIndexBuffer, 0, bytes, indices.byteOffset, indices.byteLength);
    device.queue.writeBuffer(
      oceanIndexBuffer,
      0,
      oceanIndices.buffer,
      oceanIndices.byteOffset,
      oceanIndices.byteLength,
    );
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i--) {
      try {
        owned[i]?.destroy();
      } catch {
        // Best-effort transactional rollback
      }
    }
    throw err;
  }

  let isDisposed = false;
  return {
    manifest,
    meshes,
    meshVertsBuffer,
    meshIndexBuffer,
    oceanIndexBuffer,
    oceanIndexCount: OCEAN_INDEX_COUNT,
    get disposed() {
      return isDisposed;
    },
    dispose(): void {
      if (isDisposed) return;
      isDisposed = true;
      meshVertsBuffer.destroy();
      meshIndexBuffer.destroy();
      oceanIndexBuffer.destroy();
    },
  };
}
