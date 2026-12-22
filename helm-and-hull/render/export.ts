// Structured 2D projected bounding-box + composite entity-ID + rendered camera-pose export
// built on `core/render/projection.ts` (`exportGbufferFrame`).

import {
  exportGbufferFrame,
  type GbufferCameraPose,
  type GbufferEntityInput,
  type GbufferFrameExport,
  type ProjectedEntityBox,
} from "@hull-lang/engine/core/render/projection";
import type { HullProgram } from "../sim.hull?wasm";

export type { GbufferCameraPose, GbufferFrameExport, ProjectedEntityBox };

export const ENTITY_KIND_SHIP = 1;
export const ENTITY_KIND_OBSTACLE = 2;
export const ENTITY_KIND_PROJECTILE = 3;
export const ENTITY_KIND_DEBRIS = 4;

/**
 * Encodes a collision-free 32-bit composite entity ID:
 * `(kindCode << 24) | ((slot & 0xff) << 16) | (gen & 0xffff)`.
 */
export function encodeCompositeEntityId(kindCode: number, slot: number, gen: number): number {
  return (((kindCode & 0xff) << 24) | ((slot & 0xff) << 16) | (gen & 0xffff)) >>> 0;
}

/**
 * Exports 2D screen-space entity boxes, collision-free composite entity IDs, and the
 * exact rendered camera pose (matching `StormSceneRenderer` framing + shake).
 */
export function exportStormGbuffer(
  prog: HullProgram,
  camera: GbufferCameraPose,
  width: number,
  height: number,
): GbufferFrameExport {
  const { Clock, Ships, Obstacles, Projectiles, FloatingDebris } = prog.tables;
  const entities: GbufferEntityInput[] = [];

  const shipCount = Math.min(Ships.len, 32);
  for (let i = 0; i < shipCount; i++) {
    const s = (Ships.order[i] ?? 0) & 31;
    if ((Ships.status[s] ?? 2) === 2) continue;
    const x = Ships.x[s] ?? 0;
    const y = Ships.y[s] ?? 0;
    const z = Ships.z[s] ?? 0;
    const maxHp = Math.max(1, Ships.max_hp[s] ?? 1);
    const gen = ((Ships.self_h[s] ?? 0) >>> 16) & 0xffff;
    entities.push({
      id: String(encodeCompositeEntityId(ENTITY_KIND_SHIP, s, gen)),
      slot: s,
      kind: "ship",
      meta: {
        team: (Ships.team[s] ?? 0) >>> 0,
        hpRatio: Math.max(0, Math.min(1, (Ships.hp[s] ?? 0) / maxHp)),
      },
      center: [x, y + 4.5, z],
      halfExtents: [4.5, 5.8, 6.2],
      worldPos: [x, y, z],
    });
  }

  const rockCount = Math.min(Obstacles.len, 16);
  for (let i = 0; i < rockCount; i++) {
    const x = Obstacles.x[i] ?? 0;
    const y = Obstacles.y[i] ?? 0;
    const z = Obstacles.z[i] ?? 0;
    const r = Obstacles.radius[i] ?? 8;
    const h = Obstacles.height[i] ?? 16;
    entities.push({
      id: String(encodeCompositeEntityId(ENTITY_KIND_OBSTACLE, i, 0)),
      slot: i,
      kind: "obstacle",
      meta: { team: 255, hpRatio: 1 },
      center: [x, y + h * 0.45, z],
      halfExtents: [r, h * 0.55, r],
      worldPos: [x, y, z],
    });
  }

  const projCount = Math.min(Projectiles.len, 256);
  for (let i = 0; i < projCount; i++) {
    const ps = (Projectiles.order[i] ?? 0) & 255;
    if ((Projectiles.alive[ps] ?? 0) === 0) continue;
    const x = Projectiles.x[ps] ?? 0;
    const y = Projectiles.y[ps] ?? 0;
    const z = Projectiles.z[ps] ?? 0;
    const gen = (Projectiles.self_handle[ps] ?? ps) & 0xffff;
    entities.push({
      id: String(encodeCompositeEntityId(ENTITY_KIND_PROJECTILE, ps, gen)),
      slot: ps,
      kind: "projectile",
      meta: { team: (Projectiles.team[ps] ?? 0) >>> 0, hpRatio: 1 },
      center: [x, y, z],
      halfExtents: [0.5, 0.5, 0.5],
      worldPos: [x, y, z],
    });
  }

  const debrisCount = Math.min(FloatingDebris.len, 256);
  for (let i = 0; i < debrisCount; i++) {
    const ds = (FloatingDebris.order[i] ?? 0) & 255;
    if ((FloatingDebris.alive[ds] ?? 0) === 0) continue;
    const x = FloatingDebris.x[ds] ?? 0;
    const y = FloatingDebris.y[ds] ?? 0;
    const z = FloatingDebris.z[ds] ?? 0;
    const sc = FloatingDebris.scale[ds] ?? 1;
    const gen = (FloatingDebris.self_handle[ds] ?? ds) & 0xffff;
    entities.push({
      id: String(encodeCompositeEntityId(ENTITY_KIND_DEBRIS, ds, gen)),
      slot: ds,
      kind: "debris",
      meta: { team: 255, hpRatio: 1 },
      center: [x, y, z],
      halfExtents: [sc, sc * 0.6, sc],
      worldPos: [x, y, z],
    });
  }

  return exportGbufferFrame({
    tick: (Clock.tick[0] ?? 0) >>> 0,
    simTime: Clock.sim_time[0] ?? 0,
    width,
    height,
    camera,
    entities,
  });
}
