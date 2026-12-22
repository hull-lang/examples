// Pipeline construction, zero-alloc uniform packers, and 4x4 inversion for StormSceneRenderer.

import { createRenderBindGroup } from "@hull-lang/sdk";
import skyShader, {
  SKY_ENTRY_BINDINGS as SKY_EB,
  SKY_ENTRY_POINTS as SKY_EP,
  SKY_STRUCT_SIZES as SKY_SIZES,
} from "@hull-lang/engine/parts/atmosphere/sky";
import oceanShader, {
  OCEAN_ENTRY_BINDINGS as OCEAN_EB,
  OCEAN_ENTRY_POINTS as OCEAN_EP,
  OCEAN_STRUCT_SIZES as OCEAN_SIZES,
} from "@hull-lang/engine/parts/water/ocean";
import { OCEAN_GRID_EXTENT, OCEAN_GRID_RES } from "./assets";
import type { SceneExtractState } from "./extract";
import type { HullProgram } from "../sim.hull?wasm";
import shipsShader, {
  ENTRY_BINDINGS as SHIPS_EB,
  ENTRY_POINTS as SHIPS_EP,
  STRUCT_SIZES as SHIPS_SIZES,
} from "./ships.hull?render";

const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;

const SUN_LEN = Math.hypot(0.76, 0.24, 0.6);
export const SUN_X = 0.76 / SUN_LEN;
export const SUN_Y = 0.24 / SUN_LEN;
export const SUN_Z = 0.6 / SUN_LEN;

export interface ScenePipelineBundle {
  readonly skyUniformBuf: GPUBuffer;
  readonly oceanUniformBuf: GPUBuffer;
  readonly sceneUniformBuf: GPUBuffer;
  readonly skyPipeline: GPURenderPipeline;
  readonly oceanPipeline: GPURenderPipeline;
  readonly shipsPipeline: GPURenderPipeline;
  readonly cutoutPipeline: GPURenderPipeline;
  readonly skyBindGroup: GPUBindGroup;
  readonly oceanBindGroup: GPUBindGroup;
  readonly shipsBindGroup: GPUBindGroup;
  readonly cutoutBindGroup: GPUBindGroup;
  dispose(): void;
}

export interface ScenePipelineInputs {
  readonly meshVertsBuf: GPUBuffer;
  readonly instancesBuf: GPUBuffer;
  readonly visibleBuf: GPUBuffer;
  readonly transformsBuf: GPUBuffer;
  readonly shipsBuf: GPUBuffer;
  readonly hullSectionsBuf: GPUBuffer;
}

/** Zero-allocation 4x4 column-major matrix inversion (`out = m^-1`). */
export function mat4InvertInto(out: Float32Array, m: Float32Array): void {
  const m00 = m[0] ?? 0, m01 = m[1] ?? 0, m02 = m[2] ?? 0, m03 = m[3] ?? 0;
  const m10 = m[4] ?? 0, m11 = m[5] ?? 0, m12 = m[6] ?? 0, m13 = m[7] ?? 0;
  const m20 = m[8] ?? 0, m21 = m[9] ?? 0, m22 = m[10] ?? 0, m23 = m[11] ?? 0;
  const m30 = m[12] ?? 0, m31 = m[13] ?? 0, m32 = m[14] ?? 0, m33 = m[15] ?? 0;

  const b00 = m00 * m11 - m01 * m10, b01 = m00 * m12 - m02 * m10, b02 = m00 * m13 - m03 * m10;
  const b03 = m01 * m12 - m02 * m11, b04 = m01 * m13 - m03 * m11, b05 = m02 * m13 - m03 * m12;
  const b06 = m20 * m31 - m21 * m30, b07 = m20 * m32 - m22 * m30, b08 = m20 * m33 - m23 * m30;
  const b09 = m21 * m32 - m22 * m31, b10 = m21 * m33 - m23 * m31, b11 = m22 * m33 - m23 * m32;

  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  const inv = Math.abs(det) > 1e-12 ? 1 / det : 0;

  out[0] = (m11 * b11 - m12 * b10 + m13 * b09) * inv;
  out[1] = (m02 * b10 - m01 * b11 - m03 * b09) * inv;
  out[2] = (m31 * b05 - m32 * b04 + m33 * b03) * inv;
  out[3] = (m22 * b04 - m21 * b05 - m23 * b03) * inv;
  out[4] = (m12 * b08 - m10 * b11 - m13 * b07) * inv;
  out[5] = (m00 * b11 - m02 * b08 + m03 * b07) * inv;
  out[6] = (m32 * b02 - m30 * b05 - m33 * b01) * inv;
  out[7] = (m20 * b05 - m22 * b02 + m23 * b01) * inv;
  out[8] = (m10 * b10 - m11 * b08 + m13 * b06) * inv;
  out[9] = (m01 * b08 - m00 * b10 - m03 * b06) * inv;
  out[10] = (m30 * b04 - m31 * b02 + m33 * b00) * inv;
  out[11] = (m21 * b02 - m20 * b04 - m23 * b00) * inv;
  out[12] = (m11 * b07 - m10 * b09 - m12 * b06) * inv;
  out[13] = (m00 * b09 - m01 * b07 + m02 * b06) * inv;
  out[14] = (m31 * b01 - m30 * b03 - m32 * b00) * inv;
  out[15] = (m20 * b03 - m21 * b01 + m22 * b00) * inv;
}

export async function buildScenePipelines(
  device: GPUDevice,
  targetFormat: GPUTextureFormat,
  msaaCount: number,
  res: ScenePipelineInputs,
): Promise<ScenePipelineBundle> {
  const owned: GPUBuffer[] = [];
  let skyUniformBuf: GPUBuffer;
  let oceanUniformBuf: GPUBuffer;
  let sceneUniformBuf: GPUBuffer;

  try {
    skyUniformBuf = device.createBuffer({ label: "helm-sky-uniforms", size: SKY_SIZES.SkyUniformsUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    owned.push(skyUniformBuf);
    oceanUniformBuf = device.createBuffer({ label: "helm-ocean-uniforms", size: OCEAN_SIZES.OceanUniformsUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    owned.push(oceanUniformBuf);
    sceneUniformBuf = device.createBuffer({ label: "helm-scene-uniforms", size: SHIPS_SIZES.SceneUniformsUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    owned.push(sceneUniformBuf);

    const skyMod = device.createShaderModule({ label: "helm-sky-shader", code: skyShader });
    const oceanMod = device.createShaderModule({ label: "helm-ocean-shader", code: oceanShader });
    const shipsMod = device.createShaderModule({ label: "helm-ships-shader", code: shipsShader });

    const makeShipsPipe = (label: string, fsEntry: string): Promise<GPURenderPipeline> =>
      device.createRenderPipelineAsync({
        label,
        layout: "auto",
        vertex: { module: shipsMod, entryPoint: SHIPS_EP.vs_ships },
        fragment: { module: shipsMod, entryPoint: fsEntry, targets: [{ format: targetFormat }] },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
        multisample: { count: msaaCount },
      });

    const [skyPipeline, oceanPipeline, shipsPipeline, cutoutPipeline] = await Promise.all([
      device.createRenderPipelineAsync({
        label: "helm-sky-pipeline",
        layout: "auto",
        vertex: { module: skyMod, entryPoint: SKY_EP.vs_sky },
        fragment: { module: skyMod, entryPoint: SKY_EP.fs_sky, targets: [{ format: targetFormat }] },
        primitive: { topology: "triangle-list" },
        depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
        multisample: { count: msaaCount },
      }),
      device.createRenderPipelineAsync({
        label: "helm-ocean-pipeline",
        layout: "auto",
        vertex: { module: oceanMod, entryPoint: OCEAN_EP.vs_ocean },
        fragment: { module: oceanMod, entryPoint: OCEAN_EP.fs_ocean, targets: [{ format: targetFormat }] },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
        multisample: { count: msaaCount },
      }),
      makeShipsPipe("helm-ships-pipeline", SHIPS_EP.fs_ships),
      makeShipsPipe("helm-ships-cutout-pipeline", SHIPS_EP.fs_ships_cutout),
    ]);

    const skyBindGroup = createRenderBindGroup(
      device, skyPipeline, SKY_EB.vs_sky, SKY_EB.fs_sky, 0,
      { _tbl_SkyUniforms: skyUniformBuf }, { label: "helm-sky-bg" },
    );
    const oceanBindGroup = createRenderBindGroup(
      device, oceanPipeline, OCEAN_EB.vs_ocean, OCEAN_EB.fs_ocean, 0,
      { _tbl_OceanUniforms: oceanUniformBuf }, { label: "helm-ocean-bg" },
    );
    const shipRes = {
      _tbl_SceneUniforms: sceneUniformBuf,
      _tbl_MeshVerts: res.meshVertsBuf,
      _tbl_RenderInstances: res.instancesBuf,
      _tbl_CullVisible: res.visibleBuf,
      _tbl_Transforms: res.transformsBuf,
      _tbl_Ships: res.shipsBuf,
      _tbl_HullSections: res.hullSectionsBuf,
    };
    const shipsBindGroup = createRenderBindGroup(
      device, shipsPipeline, SHIPS_EB.vs_ships, SHIPS_EB.fs_ships, 0, shipRes, { label: "helm-ships-bg" },
    );
    const cutoutBindGroup = createRenderBindGroup(
      device, cutoutPipeline, SHIPS_EB.vs_ships, SHIPS_EB.fs_ships_cutout, 0, shipRes, { label: "helm-ships-cutout-bg" },
    );

    let disposed = false;
    return {
      skyUniformBuf, oceanUniformBuf, sceneUniformBuf,
      skyPipeline, oceanPipeline, shipsPipeline, cutoutPipeline,
      skyBindGroup, oceanBindGroup, shipsBindGroup, cutoutBindGroup,
      dispose(): void {
        if (disposed) return;
        disposed = true;
        skyUniformBuf.destroy();
        oceanUniformBuf.destroy();
        sceneUniformBuf.destroy();
      },
    };
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i--) {
      try { owned[i]?.destroy(); } catch { /* rollback */ }
    }
    throw err;
  }
}

export function packSkyUniforms(
  out: Float32Array, invViewProj: Float32Array,
  camX: number, camY: number, camZ: number,
  simTime: number, storm: number, windAngle: number, lightning: number, isSrgb: number,
): void {
  // SkyUniformsUniform (128B): cam_pos@0, env0@4, env1@8, inv_view_proj@12, sun_dir@28
  out[0] = camX; out[1] = camY; out[2] = camZ; out[3] = 1;
  out[4] = simTime; out[5] = storm; out[6] = lightning; out[7] = isSrgb;
  out[8] = windAngle; out[9] = camY; out[10] = 0; out[11] = 0;
  out.set(invViewProj, 12);
  out[28] = SUN_X; out[29] = SUN_Y; out[30] = SUN_Z; out[31] = 0;
}

export function packOceanUniforms(
  out: Float32Array, viewProj: Float32Array, ext: SceneExtractState,
  camX: number, camY: number, camZ: number, tgtX: number, tgtZ: number,
  arenaRadius: number, simTime: number, lightning: number, isSrgb: number,
  activeSide: number, aimYaw: number,
): void {
  // OceanUniformsUniform (240B): aim0@0, cam_pos@4, env0@8, flags0@12, grid0@16, player0@20, sun_dir@24, view_proj@28, wake0..3@44..59
  out[0] = ext.portReady; out[1] = ext.stbdReady; out[2] = activeSide; out[3] = aimYaw;
  out[4] = camX; out[5] = camY; out[6] = camZ; out[7] = 1;
  out[8] = simTime; out[9] = ext.storm; out[10] = ext.windAngle; out[11] = ext.windSpeed;
  out[12] = lightning; out[13] = isSrgb; out[14] = ext.playerAlive; out[15] = ext.wakeCount;
  out[16] = Math.round(tgtX / 4) * 4; out[17] = Math.round(tgtZ / 4) * 4;
  out[18] = OCEAN_GRID_RES; out[19] = OCEAN_GRID_EXTENT;
  out[20] = ext.playerX; out[21] = ext.playerZ; out[22] = ext.playerYaw; out[23] = arenaRadius;
  out[24] = SUN_X; out[25] = SUN_Y; out[26] = SUN_Z; out[27] = 0;
  out.set(viewProj, 28);
  out.set(ext.wakes, 44);
}

export function packSceneUniforms(
  out: Float32Array, viewProj: Float32Array, camBasis: Float32Array, ext: SceneExtractState,
  camX: number, camY: number, camZ: number, fov: number, aspect: number,
  width: number, height: number, simTime: number, alpha: number, lightning: number, isSrgb: number,
): void {
  // SceneUniformsUniform (208B): batch_base0@0, batch_base1@4, cam_fwd@8, cam_pos@12, cam_right@16, cam_up@20, env0@24, env1@28, sun_dir@32, view_proj@36
  const tanHalf = Math.tan(fov * 0.5);
  out.set(ext.batchBases, 0);
  out[8] = camBasis[6] ?? 0; out[9] = camBasis[7] ?? 0; out[10] = camBasis[8] ?? 1; out[11] = 0;
  out[12] = camX; out[13] = camY; out[14] = camZ; out[15] = 1;
  out[16] = (camBasis[0] ?? 1) * tanHalf * aspect;
  out[17] = (camBasis[1] ?? 0) * tanHalf * aspect;
  out[18] = (camBasis[2] ?? 0) * tanHalf * aspect;
  out[19] = 0;
  out[20] = (camBasis[3] ?? 0) * tanHalf;
  out[21] = (camBasis[4] ?? 1) * tanHalf;
  out[22] = (camBasis[5] ?? 0) * tanHalf;
  out[23] = 0;
  out[24] = simTime; out[25] = ext.storm; out[26] = alpha; out[27] = ext.windAngle;
  out[28] = lightning; out[29] = isSrgb; out[30] = 2 / width; out[31] = 2 / height;
  out[32] = SUN_X; out[33] = SUN_Y; out[34] = SUN_Z; out[35] = 0;
  out.set(viewProj, 36);
}

export interface PresentationFollowCamera {
  slot: number;
  posX: number; posY: number; posZ: number;
  tgtX: number; tgtY: number; tgtZ: number;
}

export function createPresentationFollowCamera(): PresentationFollowCamera {
  return { slot: -1, posX: 0, posY: 20, posZ: 0, tgtX: 0, tgtY: 2, tgtZ: 0 };
}

/** Presentation-only follow camera for non-slot-0 clients (never mutates Wasm Camera slab). */
export function resolvePresentationCamera(
  cam: PresentationFollowCamera,
  prog: HullProgram,
  controlledSlot: number,
  dt: number,
): void {
  const { Ships } = prog.tables;
  const s0 = controlledSlot & 31;
  const sx = Ships.x[s0] ?? 0, sy = Ships.y[s0] ?? 0, sz = Ships.z[s0] ?? 0;
  const syaw = Ships.yaw[s0] ?? 0, myTeam = Ships.team[s0] ?? 0;

  let tgtX = sx, tgtZ = sz, bestD2 = 1e9, bestSlot = -1;
  const n = Math.min(Ships.len, 32);
  for (let i = 0; i < n; i++) {
    const s = (Ships.order[i] ?? 0) & 31;
    if (s === s0 || (Ships.team[s] ?? 0) === myTeam || (Ships.status[s] ?? 2) !== 0) continue;
    const dx = (Ships.x[s] ?? 0) - sx, dz = (Ships.z[s] ?? 0) - sz;
    const d2 = dx * dx + dz * dz;
    if (d2 < bestD2) { bestD2 = d2; bestSlot = s; }
  }
  if (bestSlot >= 0 && bestD2 < 8100) {
    tgtX = sx + ((Ships.x[bestSlot] ?? sx) - sx) * 0.14;
    tgtZ = sz + ((Ships.z[bestSlot] ?? sz) - sz) * 0.14;
  }

  const desX = sx - Math.sin(syaw) * 34.0, desY = sy + 20.0, desZ = sz - Math.cos(syaw) * 34.0;
  const desTgtY = sy + 2.0;
  if (cam.slot !== s0 || dt <= 0) {
    cam.slot = s0;
    cam.posX = desX; cam.posY = desY; cam.posZ = desZ;
    cam.tgtX = tgtX; cam.tgtY = desTgtY; cam.tgtZ = tgtZ;
  } else {
    const blend = Math.max(0, Math.min(1, 4.5 * dt));
    cam.posX += (desX - cam.posX) * blend;
    cam.posY += (desY - cam.posY) * blend;
    cam.posZ += (desZ - cam.posZ) * blend;
    cam.tgtX += (tgtX - cam.tgtX) * blend;
    cam.tgtY += (desTgtY - cam.tgtY) * blend;
    cam.tgtZ += (tgtZ - cam.tgtZ) * blend;
  }
}
