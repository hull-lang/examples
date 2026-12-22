// Lightweight per-frame HUD, ocean-wake, and sail-pipeline metadata reader.
// All entity gathering, frustum culling, and indirect-draw compaction live in `.hull`
// (`sim/render_stage.hull` Wasm zero-copy staging + `@hull-lang/engine/core/render/cull.hull` GPU `@compute`).

import type { CullDrawTemplate } from "@hull-lang/engine/core/render/cull";
import type { HullProgram } from "../sim.hull?wasm";
import type { SceneMeshSet } from "./assets";

export const DRAW_SLOT_COUNT = 8;
export const OPAQUE_NON_SAIL_SLOTS = 7;
export const SAIL_DRAW_SLOT = 7;

const SHIP_ACTIVE = 0;
const SHIP_SUNK = 2;
const SAIL_TORN = 3;

export interface SceneExtractState {
  readonly batchBases: Float32Array;
  readonly drawTemplates: readonly CullDrawTemplate[];
  readonly wakes: Float32Array;
  readonly instanceCount: number;
  readonly hasTornSails: boolean;
  readonly maxShipRows: number;
  readonly playerX: number;
  readonly playerZ: number;
  readonly playerYaw: number;
  readonly playerAlive: number;
  readonly portReady: number;
  readonly stbdReady: number;
  readonly wakeCount: number;
  readonly storm: number;
  readonly windAngle: number;
  readonly windSpeed: number;
}

export interface SceneExtractor {
  readonly state: SceneExtractState;
  gather(prog: HullProgram, controlledSlot?: number): SceneExtractState;
}

export function createSceneExtractor(meshes: SceneMeshSet, batchStride = 256): SceneExtractor {
  const batchBases = new Float32Array(DRAW_SLOT_COUNT);
  for (let s = 0; s < DRAW_SLOT_COUNT; s++) {
    batchBases[s] = s * batchStride;
  }

  const drawTemplates: readonly CullDrawTemplate[] = meshes.bySlot.map((m, slot) => ({
    count: m.indexCount,
    first: m.indexOffset,
    baseOrFirstInstance: slot << 16,
    firstInstance: 0,
  }));

  const wakes = new Float32Array(16);
  const state = {
    batchBases,
    drawTemplates,
    wakes,
    instanceCount: 0,
    hasTornSails: false,
    maxShipRows: 0,
    playerX: 0,
    playerZ: 0,
    playerYaw: 0,
    playerAlive: 0,
    portReady: 1,
    stbdReady: 1,
    wakeCount: 0,
    storm: 0.85,
    windAngle: 0,
    windSpeed: 14,
  };

  const gather = (prog: HullProgram, controlledSlot?: number): SceneExtractState => {
    const { Environment, Ships, ShipDefs, CannonDefs, CullItems } = prog.tables;

    state.storm = Environment.storm[0] ?? 0.85;
    state.windAngle = Environment.wind_angle[0] ?? 0;
    state.windSpeed = Environment.wind_speed[0] ?? 14;

    const shipCount = Math.min(Ships.len, 32);
    const pSlot =
      controlledSlot !== undefined && controlledSlot >= 0 && controlledSlot < 32
        ? (controlledSlot & 31)
        : shipCount > 0
          ? ((Ships.order[0] ?? 0) & 31)
          : 0;
    state.playerAlive = shipCount > 0 && (Ships.status[pSlot] ?? SHIP_SUNK) === SHIP_ACTIVE ? 1 : 0;
    state.playerX = Ships.x[pSlot] ?? 0;
    state.playerZ = Ships.z[pSlot] ?? 0;
    state.playerYaw = Ships.yaw[pSlot] ?? 0;

    // Exact reload readiness from CannonDefs.reload_sec via ShipDefs.cannon_def_id.
    const pDef = (Ships.def_id[pSlot] ?? 0) & 3;
    const cDef = (ShipDefs.cannon_def_id[pDef] ?? 0) & 3;
    const reloadSec = Math.max(0.05, CannonDefs.reload_sec[cDef] ?? 1.65);
    const portCd = Ships.port_cd[pSlot] ?? 0;
    const stbdCd = Ships.stbd_cd[pSlot] ?? 0;
    state.portReady = portCd <= 0.01 ? 1 : Math.max(0, 1 - portCd / reloadSec);
    state.stbdReady = stbdCd <= 0.01 ? 1 : Math.max(0, 1 - stbdCd / reloadSec);

    // Lightweight metadata pass over Ships (<= 32 rows): 4 ocean wakes, maxShipRows, torn-sail flag.
    let wakeIdx = 0;
    let maxShipRows = 0;
    let hasTornSails = false;
    for (let i = 0; i < shipCount; i++) {
      const s = (Ships.order[i] ?? 0) & 31;
      if (s + 1 > maxShipRows) maxShipRows = s + 1;
      const status = Ships.status[s] ?? SHIP_SUNK;
      if (status === SHIP_SUNK) continue;
      if (((Ships.sail[s] ?? 0) & 3) === SAIL_TORN) hasTornSails = true;
      if (wakeIdx < 4) {
        const spdNorm = Math.min(1, Math.hypot(Ships.vx[s] ?? 0, Ships.vz[s] ?? 0) / 15.0);
        const syaw = Ships.yaw[s] ?? 0;
        const o = wakeIdx * 4;
        wakes[o] = Ships.x[s] ?? 0;
        wakes[o + 1] = Ships.z[s] ?? 0;
        wakes[o + 2] = Math.sin(syaw) * spdNorm;
        wakes[o + 3] = Math.cos(syaw) * spdNorm;
        wakeIdx += 1;
      }
    }
    for (let w = wakeIdx; w < 4; w++) {
      const o = w * 4;
      wakes[o] = 0;
      wakes[o + 1] = 0;
      wakes[o + 2] = 0;
      wakes[o + 3] = 0;
    }

    state.wakeCount = wakeIdx;
    state.maxShipRows = maxShipRows;
    state.hasTornSails = hasTornSails;
    state.instanceCount = CullItems.len;
    return state;
  };

  return { state, gather };
}
