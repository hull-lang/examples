// Preallocated DebugDraws slab generator for Helm & Hull (ship OBBs, buoyancy probes,
// ballistic velocity rays, rock hazard rings, and wind compass arrow).

import type { HullLayout, HullProgram } from "../sim.hull?wasm";

const MAX_DEBUG_SEGS = 512;
const SHIP_SUNK = 2;

function packRgbaU32(r: number, g: number, b: number, a = 254): number {
  return (((a & 255) << 24) | ((b & 255) << 16) | ((g & 255) << 8) | (r & 255)) >>> 0;
}

export interface DebugDrawsBuilder {
  readonly bytes: Uint8Array;
  populate(prog: HullProgram): number;
}

export function createDebugDrawsBuilder(layout: HullLayout): DebugDrawsBuilder {
  const dbgLayout = layout.tables.DebugDraws;
  const staging = new ArrayBuffer(dbgLayout.totalBytes);
  const bytes = new Uint8Array(staging);
  const u32View = new Uint32Array(staging);
  const axCol = new Float32Array(staging, dbgLayout.columns.ax.relOffset, MAX_DEBUG_SEGS);
  const ayCol = new Float32Array(staging, dbgLayout.columns.ay.relOffset, MAX_DEBUG_SEGS);
  const azCol = new Float32Array(staging, dbgLayout.columns.az.relOffset, MAX_DEBUG_SEGS);
  const bxCol = new Float32Array(staging, dbgLayout.columns.bx.relOffset, MAX_DEBUG_SEGS);
  const byCol = new Float32Array(staging, dbgLayout.columns.by.relOffset, MAX_DEBUG_SEGS);
  const bzCol = new Float32Array(staging, dbgLayout.columns.bz.relOffset, MAX_DEBUG_SEGS);
  const colCol = new Uint32Array(staging, dbgLayout.columns.color_u32.relOffset, MAX_DEBUG_SEGS);
  const kindCol = new Uint32Array(staging, dbgLayout.columns.kind.relOffset, MAX_DEBUG_SEGS);

  const populate = (prog: HullProgram): number => {
    const { DebugDraws, Ships, Colliders, Projectiles, Obstacles, Environment } = prog.tables;
    let count = 0;
    const addLine = (
      ax: number, ay: number, az: number,
      bx: number, by: number, bz: number,
      color: number, kind = 1,
    ): void => {
      if (count >= MAX_DEBUG_SEGS) return;
      axCol[count] = ax; ayCol[count] = ay; azCol[count] = az;
      bxCol[count] = bx; byCol[count] = by; bzCol[count] = bz;
      colCol[count] = color; kindCol[count] = kind;
      count += 1;
    };

    const wasmDbg = Math.min(DebugDraws.len, MAX_DEBUG_SEGS);
    for (let i = 0; i < wasmDbg; i++) {
      addLine(
        DebugDraws.ax[i] ?? 0, DebugDraws.ay[i] ?? 0, DebugDraws.az[i] ?? 0,
        DebugDraws.bx[i] ?? 0, DebugDraws.by[i] ?? 0, DebugDraws.bz[i] ?? 0,
        DebugDraws.color_u32[i] ?? 0xffffffff, DebugDraws.kind[i] ?? 0,
      );
    }

    const shipCount = Math.min(Ships.len, 32);
    const colCyan = packRgbaU32(60, 235, 255);
    const colFriend = packRgbaU32(80, 255, 130);
    const colEnemy = packRgbaU32(255, 92, 72);
    for (let i = 0; i < shipCount; i++) {
      const s = (Ships.order[i] ?? 0) & 31;
      if ((Ships.status[s] ?? SHIP_SUNK) === SHIP_SUNK) continue;
      const sx = Ships.x[s] ?? 0, sy = Ships.y[s] ?? 0, sz = Ships.z[s] ?? 0;
      const syaw = Ships.yaw[s] ?? 0;
      const fx = Math.sin(syaw), fz = Math.cos(syaw), rx = Math.cos(syaw), rz = -Math.sin(syaw);
      const cidx = Ships.collider_idx[s] ?? -1;
      const hx = cidx >= 0 ? (Colliders.half_x[cidx] ?? 2.4) : 2.4;
      const hz = cidx >= 0 ? (Colliders.half_z[cidx] ?? 5.4) : 5.4;
      const hy = cidx >= 0 ? (Colliders.half_y[cidx] ?? 4.2) : 4.2;
      const boxCol = (Ships.team[s] ?? 0) === 0 ? colFriend : colEnemy;
      const y0 = sy - 1.2, y1 = sy + hy + 1.5;
      const c0x = sx - rx * hx - fx * hz, c0z = sz - rz * hx - fz * hz;
      const c1x = sx + rx * hx - fx * hz, c1z = sz + rz * hx - fz * hz;
      const c2x = sx + rx * hx + fx * hz, c2z = sz + rz * hx + fz * hz;
      const c3x = sx - rx * hx + fx * hz, c3z = sz - rz * hx + fz * hz;
      addLine(c0x, y0, c0z, c1x, y0, c1z, boxCol);
      addLine(c1x, y0, c1z, c2x, y0, c2z, boxCol);
      addLine(c2x, y0, c2z, c3x, y0, c3z, boxCol);
      addLine(c3x, y0, c3z, c0x, y0, c0z, boxCol);
      addLine(c0x, y1, c0z, c1x, y1, c1z, boxCol);
      addLine(c1x, y1, c1z, c2x, y1, c2z, boxCol);
      addLine(c2x, y1, c2z, c3x, y1, c3z, boxCol);
      addLine(c3x, y1, c3z, c0x, y1, c0z, boxCol);
      addLine(c0x, y0, c0z, c0x, y1, c0z, boxCol);
      addLine(c1x, y0, c1z, c1x, y1, c1z, boxCol);
      addLine(c2x, y0, c2z, c2x, y1, c2z, boxCol);
      addLine(c3x, y0, c3z, c3x, y1, c3z, boxCol);
      addLine(sx + fx * hz, sy - 2, sz + fz * hz, sx + fx * hz, sy + 3.2, sz + fz * hz, colCyan, 2);
      addLine(sx - fx * hz, sy - 2, sz - fz * hz, sx - fx * hz, sy + 3.2, sz - fz * hz, colCyan, 2);
      addLine(sx + rx * hx, sy - 2, sz + rz * hx, sx + rx * hx, sy + 3.2, sz + rz * hx, colCyan, 2);
      addLine(sx - rx * hx, sy - 2, sz - rz * hx, sx - rx * hx, sy + 3.2, sz - rz * hx, colCyan, 2);
    }

    const colGold = packRgbaU32(255, 224, 68);
    const projCount = Math.min(Projectiles.len, 128);
    for (let i = 0; i < projCount; i++) {
      const ps = (Projectiles.order[i] ?? 0) & 255;
      if ((Projectiles.alive[ps] ?? 0) === 0) continue;
      const px = Projectiles.x[ps] ?? 0, py = Projectiles.y[ps] ?? 0, pz = Projectiles.z[ps] ?? 0;
      addLine(
        px, py, pz,
        px + (Projectiles.vx[ps] ?? 0) * 0.25,
        py + (Projectiles.vy[ps] ?? 0) * 0.25,
        pz + (Projectiles.vz[ps] ?? 0) * 0.25,
        colGold, 3,
      );
    }

    const colAmber = packRgbaU32(255, 168, 56);
    const rockCount = Math.min(Obstacles.len, 16);
    for (let i = 0; i < rockCount; i++) {
      const ox = Obstacles.x[i] ?? 0, oz = Obstacles.z[i] ?? 0, r = Obstacles.radius[i] ?? 8;
      for (let seg = 0; seg < 8; seg++) {
        const a0 = (seg / 8) * Math.PI * 2, a1 = ((seg + 1) / 8) * Math.PI * 2;
        addLine(
          ox + Math.cos(a0) * r, 2.5, oz + Math.sin(a0) * r,
          ox + Math.cos(a1) * r, 2.5, oz + Math.sin(a1) * r,
          colAmber, 4,
        );
      }
    }

    if (shipCount > 0) {
      const p0 = (Ships.order[0] ?? 0) & 31;
      const wx = Ships.x[p0] ?? 0, wy = (Ships.y[p0] ?? 0) + 12.5, wz = Ships.z[p0] ?? 0;
      const wang = Environment.wind_angle[0] ?? 0;
      const wdx = Math.sin(wang) * 9, wdz = Math.cos(wang) * 9;
      const colWind = packRgbaU32(128, 212, 255);
      addLine(wx, wy, wz, wx + wdx, wy, wz + wdz, colWind, 5);
      addLine(wx + wdx, wy, wz + wdz, wx + wdx * 0.72 - wdz * 0.2, wy, wz + wdz * 0.72 + wdx * 0.2, colWind, 5);
      addLine(wx + wdx, wy, wz + wdz, wx + wdx * 0.72 + wdz * 0.2, wy, wz + wdz * 0.72 - wdx * 0.2, colWind, 5);
    }

    u32View[0] = count >>> 0;
    return count;
  };

  return { bytes, populate };
}
