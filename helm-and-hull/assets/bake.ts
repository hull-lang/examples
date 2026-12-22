// CLI asset baker for HELM & HULL Storage-Buffer Vertex Pulling Mega-Buffer (hull-megabuf-v1).
// Packs procedural meshes, optional --glb=<name:path> overrides, and optional --hull3d=<program.js>
// into one 16-byte-aligned binary + JSON manifest validated via core/mesh/codec.ts.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import {
  buildMegaBuf, parseMegaBufManifest, validateMegaBuf,
  type MegaBufBuildResult, type MegaBufMeshInput,
} from "@hull-lang/engine/core/mesh/codec";
import { parseGlb } from "@hull-lang/engine/core/mesh/glb";
import { buildCannonball, buildDebrisBarrel, buildDebrisCrate, buildDebrisPlank } from "./debris.ts";
import { createMeshBuilder, MAT } from "./geometry.ts";
import { convertZUpToYUp, item, packRgba8, packRgba8AsF32, type Rgb } from "./math.ts";
import { buildSeaRock } from "./obstacles.ts";
import { buildShipMast, buildShipSail } from "./rigging.ts";
import { buildShipHull } from "./vessels.ts";

export { buildMegaBuf, convertZUpToYUp, packRgba8, packRgba8AsF32 };

const MAX_VERTICES = 10500;
const MAX_INDICES = 58000;

/** The eight active HELM & HULL procedural meshes, in manifest order. */
export function buildProceduralMeshes(): MegaBufMeshInput[] {
  return [
    buildShipHull(),
    buildShipMast(),
    buildShipSail(),
    buildSeaRock(),
    buildCannonball(),
    buildDebrisPlank(),
    buildDebrisCrate(),
    buildDebrisBarrel(),
  ];
}

/** Fail the bake on any NaN or Inf, packed colours included. */
function assertFiniteMesh(m: MegaBufMeshInput): void {
  const arrays = [
    ["positions", m.positions],
    ["normals", m.normals],
    ["uvsColors", m.uvsColors],
  ] as const;
  for (const [label, arr] of arrays) {
    const bad = arr.findIndex((v) => !Number.isFinite(v));
    if (bad >= 0) throw new Error(`${m.name}: ${label}[${bad}] is not finite`);
  }
}

/** Validates finite attributes on all meshes and packs them via core/mesh/codec.ts. */
export function bakeMegaBuffer(meshes: readonly MegaBufMeshInput[]): MegaBufBuildResult {
  for (const m of meshes) assertFiniteMesh(m);
  return buildMegaBuf(meshes);
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function readFloatArray(obj: Record<string, unknown>, key: string): ArrayLike<number> {
  const v = obj[key];
  if (!(v instanceof Float32Array) && !(v instanceof Float64Array) && !Array.isArray(v)) {
    throw new Error(`hull-3d table missing numeric array "${key}"`);
  }
  return v;
}

function readIntArray(obj: Record<string, unknown>, key: string): ArrayLike<number> {
  const v = obj[key];
  if (!(v instanceof Uint32Array) && !(v instanceof Int32Array) && !(v instanceof Uint16Array) && !Array.isArray(v)) {
    throw new Error(`hull-3d table missing integer array "${key}"`);
  }
  return v;
}

/**
 * Offline loader for compiled hull-3d Wasm (`dist/wasm/program.js`).
 * Converts CAD Z-up right-handed -> Engine Y-up right-handed + tri-planar UVs.
 */
export async function loadHull3dMesh(
  programJsPath: string,
  actionName = "build_vessel_clean",
  meshName = "hull3d_vessel",
): Promise<MegaBufMeshInput> {
  const mod: unknown = await import(pathToFileURL(resolve(programJsPath)).href);
  if (!isRecord(mod) || typeof mod["createProgram"] !== "function") {
    throw new Error(`hull-3d module ${programJsPath} does not export createProgram()`);
  }
  const createProgram = mod["createProgram"];
  const prog: unknown = createProgram();
  if (!isRecord(prog) || !isRecord(prog["actions"]) || !isRecord(prog["tables"]) || typeof prog["dispose"] !== "function") {
    throw new Error(`hull-3d createProgram() returned invalid program shape`);
  }
  const dispose = prog["dispose"];
  try {
    const fn = prog["actions"][actionName];
    if (typeof fn !== "function") {
      throw new Error(`hull-3d action '${actionName}' not found in ${programJsPath}`);
    }
    fn();
    const tables = prog["tables"];
    const ks = tables["KernelState"];
    const v = tables["Vertices"];
    const t = tables["Triangles"];
    if (!isRecord(ks) || !isRecord(v) || !isRecord(t)) {
      throw new Error("hull-3d program missing KernelState, Vertices, or Triangles tables");
    }
    const triCountArr = readIntArray(ks, "tri_count");
    const tc = (triCountArr[0] ?? 0) >>> 0;
    const px = readFloatArray(v, "px");
    const py = readFloatArray(v, "py");
    const pz = readFloatArray(v, "pz");
    const v0 = readIntArray(t, "v0");
    const v1 = readIntArray(t, "v1");
    const v2 = readIntArray(t, "v2");
    const matIds = readIntArray(t, "mat_id");
    const palette: readonly Rgb[] = [
      [238, 242, 246], [61, 106, 148], [202, 158, 107], [247, 249, 251],
      [27, 73, 101], [90, 110, 130], [198, 209, 220], [212, 155, 75],
    ];
    const mb = createMeshBuilder(meshName);
    for (let ti = 0; ti < tc; ti++) {
      const a = v0[ti] ?? 0;
      const b = v1[ti] ?? 0;
      const c = v2[ti] ?? 0;
      const pa = convertZUpToYUp(px[a] ?? 0, py[a] ?? 0, pz[a] ?? 0);
      const pb = convertZUpToYUp(px[b] ?? 0, py[b] ?? 0, pz[b] ?? 0);
      const pc = convertZUpToYUp(px[c] ?? 0, py[c] ?? 0, pz[c] ?? 0);
      const rgb = item(palette, ((matIds[ti] ?? 0) >>> 0) % palette.length);
      mb.pushTri(pa, pb, pc, rgb, MAT.DECK);
    }
    return mb.build();
  } finally {
    dispose();
  }
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  let outPrefix = "assets/meshes";
  const glbInputs: string[] = [];
  let hull3dPath: string | null = null;
  let hull3dAction = "build_vessel_clean";

  for (const a of args) {
    if (a.startsWith("--out=")) outPrefix = a.slice("--out=".length);
    else if (a.startsWith("--glb=")) glbInputs.push(a.slice("--glb=".length));
    else if (a.startsWith("--hull3d=")) hull3dPath = a.slice("--hull3d=".length);
    else if (a.startsWith("--scene=")) hull3dAction = a.slice("--scene=".length);
  }

  const meshes = buildProceduralMeshes();
  const vertices = meshes.reduce((n, m) => n + m.positions.length / 4, 0);
  const indices = meshes.reduce((n, m) => n + m.indices.length, 0);
  if (vertices > MAX_VERTICES || indices > MAX_INDICES) {
    throw new Error(`Procedural meshes use ${vertices}/${MAX_VERTICES} vertices and ${indices}/${MAX_INDICES} indices`);
  }

  if (hull3dPath) {
    meshes.push(await loadHull3dMesh(hull3dPath, hull3dAction, "hull3d_vessel"));
  }
  for (const spec of glbInputs) {
    const colon = spec.indexOf(":");
    const name = colon > 0 ? spec.slice(0, colon) : "glb_mesh";
    const file = colon > 0 ? spec.slice(colon + 1) : spec;
    const raw = readFileSync(resolve(file));
    const parsed = parseGlb(new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength), {
      name,
      maxIndex16: true,
      defaultMaterialId: MAT.DECK,
    });
    const idx = meshes.findIndex((m) => m.name === name);
    if (idx >= 0) meshes[idx] = parsed;
    else meshes.push(parsed);
  }

  const baked = bakeMegaBuffer(meshes);
  const binBytes = new Uint8Array(baked.buffer);
  const jsonText = JSON.stringify(baked.manifest, null, 2) + "\n";
  // Round-trip verify serialized manifest + binary buffer before touching disk.
  validateMegaBuf(parseMegaBufManifest(JSON.parse(jsonText)), binBytes);

  const binPath = resolve(`${outPrefix}.megabuf.bin`);
  const jsonPath = resolve(`${outPrefix}.megabuf.json`);
  mkdirSync(dirname(binPath), { recursive: true });
  writeFileSync(binPath, binBytes);
  writeFileSync(jsonPath, jsonText);

  console.log(
    `baked ${baked.manifest.meshes.length} meshes -> ${binPath} ` +
      `(${baked.manifest.totalVertices} verts, ${baked.manifest.totalIndices} indices, ${baked.manifest.byteLength}B)`,
  );
}

const entryArg = process.argv[1];
if (entryArg && resolve(entryArg) === resolve(new URL(import.meta.url).pathname)) {
  main().catch((err: unknown) => {
    console.error(err);
    process.exit(1);
  });
}
