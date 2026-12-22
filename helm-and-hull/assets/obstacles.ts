// Jagged volcanic basalt sea stack (`sea_rock`).
// The renderer scales it by about (10, 3, 10), so shelves are wide and thin here.

import type { MegaBufMeshInput } from "@hull-lang/engine/core/mesh/codec";
import { createMeshBuilder, MAT } from "./geometry.ts";
import {
  add, C, clamp, dot, hash, item, lerp3, mul, PAINT_GAMMA, polygonNormal, range, shade, unit,
  type Rgb, type Vec3,
} from "./math.ts";

type StackRing =
  | readonly [number, number, number, number]
  | readonly [number, number, number, number, Rgb];

export function buildSeaRock(): MegaBufMeshInput {
  const mb = createMeshBuilder("sea_rock", PAINT_GAMMA);
  const smooth = (a: number, b: number, x: number): number => {
    const t = clamp((x - a) / (b - a), 0, 1);
    return t * t * (3 - 2 * t);
  };
  // World-space slope test, after the renderer's 10:3 scale
  const isShelf = (n: Vec3): boolean => n[1] / 0.3 / Math.hypot(n[0], n[1] / 0.3, n[2]) > 0.9;

  /**
   * Sheer beds between horizontal joints. rings: [y, radius, centreX, centreZ, rock?]. `rock` colours
   * the band above the ring. Beds dip together above the sea; `slant` breaks the crown obliquely.
   */
  const stack = (rings: readonly StackRing[], segs: number, seed: number, dip: number, slant: number): void => {
    const top = rings.length - 1;
    const point = (r: number, i: number): Vec3 => {
      const ring = item(rings, r);
      const [y, rad, cx, cz] = [ring[0], ring[1], ring[2], ring[3]];
      const k = i % segs;
      const a = ((k + 0.5 * (hash(seed, k, 1) - 0.5)) / segs) * Math.PI * 2;
      // Buttresses run the full height; each bed adds its own broken edge
      const ridge = 0.1 * Math.sin(a * 2 + seed) + 0.09 * Math.sin(a * 3 - seed * 2.1) + 0.26 * (hash(seed, k, 2) - 0.5);
      const broken = 0.26 * (hash(seed, k, 10 + (r >> 1)) - 0.5);
      const rr = rad * (1 + ridge + broken);
      const [x, z] = [cx + Math.cos(a) * rr, cz + Math.sin(a) * rr];
      const tilt = dip * (x * 0.8 + z * 0.6) * smooth(0.95, 2.4, y);
      // Joint blocks have dropped or lifted, so no shelf runs level around the stack
      const slip = r > 4 && r < top ? 0.42 * (hash(seed, k >> 1, 60 + ((r + 1) >> 1)) - 0.5) : 0;
      const snapped = r === top ? slant * ((x - cx) / rad) + 0.5 * (hash(seed, k, 90) - 0.5) : 0;
      return [x, y + tilt + slip + snapped, z];
    };
    const tone = (pts: readonly Vec3[], r: number, i: number): Rgb => {
      const y = pts.reduce((m, p) => m + p[1], 0) / pts.length;
      const h = hash(seed, i, r + 70);
      const shelf = isShelf(unit(polygonNormal(pts)));
      if (y < 0.25) return shade(lerp3(C.basaltWet, C.kelp, shelf ? 0.8 : 0.35 + h * 0.4), 0.75 + h * 0.5);
      if (y < 0.95) return shade(lerp3(C.basaltWet, C.tuff, 0.12 * h), 0.7 + h * 0.3);
      if (r === top) return shade(lerp3(C.basalt, C.salt, 0.35), 0.86 + h * 0.2);
      if (shelf && y > 4) return shade(C.salt, 0.78 + h * 0.2);
      if (shelf) return shade(lerp3(C.moss, C.salt, h > 0.7 ? 0.55 : 0.08), 0.8 + h * 0.4);
      const streak = y > 3.4 && h > 0.7 ? 0.3 : 0; // guano runs down from the crown
      const baseRock = item(rings, r)[4] ?? C.basalt;
      return shade(lerp3(baseRock, C.salt, streak), 0.86 + h * 0.26);
    };
    const facet = (pts: readonly Vec3[], r: number, i: number): void => mb.face(pts, tone(pts, r, i), MAT.ROCK, [0.5, 0.5]);
    for (const r of range(top)) {
      for (const i of range(segs)) {
        const q: readonly [Vec3, Vec3, Vec3, Vec3] = [point(r, i), point(r + 1, i), point(r + 1, i + 1), point(r, i + 1)];
        const halves: readonly [readonly Vec3[], readonly Vec3[]] = [[q[0], q[1], q[2]], [q[0], q[2], q[3]]];
        const na = unit(polygonNormal(halves[0]));
        const nb = unit(polygonNormal(halves[1]));
        const faces: readonly (readonly Vec3[])[] = dot(na, nb) > 0.25 ? [q] : halves;
        for (const f of faces) facet(f, r, i); // a sharp fold becomes two facets
      }
    }
    const rim = range(segs).map((i) => point(top, i));
    const sum = rim.reduce<Vec3>((acc, p) => add(acc, p), [0, 0, 0]);
    const center = mul(sum, 1 / segs);
    const apex: Vec3 = [center[0], center[1] + 0.04, center[2]];
    for (const i of range(segs)) facet([item(rim, i), apex, item(rim, (i + 1) % segs)], top, i);
  };

  // Main stack: skirt, wave-cut notch, six beds. The centre drifts, so one flank stays a sheer cliff.
  stack([
    [-4.0, 1.12, 0, 0], [0.2, 0.84, 0, 0],
    [0.36, 0.66, -0.02, 0.02], [0.78, 0.67, -0.02, 0.02],
    [0.95, 0.86, -0.02, 0.02, C.basaltDark], [1.6, 0.87, -0.04, 0.03],
    [1.72, 0.76, -0.1, 0.05, C.basalt], [2.45, 0.74, -0.11, 0.06, C.tuff], [2.72, 0.79, -0.11, 0.06, C.basaltDark],
    [3.55, 0.72, -0.13, 0.07], [3.68, 0.57, -0.2, 0.1, C.basaltLight], [4.4, 0.55, -0.21, 0.1],
    [4.5, 0.42, -0.27, 0.13, C.basalt], [5.45, 0.34, -0.29, 0.14],
  ], 12, 5, 0.85, 0.75);

  // Offset crag across a cleft, leaning away
  stack([
    [-3.0, 0.42, 0.66, -0.42], [0.25, 0.3, 0.66, -0.42], [0.45, 0.22, 0.65, -0.41], [0.9, 0.31, 0.67, -0.42, C.basaltDark],
    [1.75, 0.28, 0.69, -0.44], [1.85, 0.23, 0.7, -0.45, C.basalt], [2.55, 0.18, 0.73, -0.47],
  ], 7, 8, -0.7, 0.4);

  // Talus: jointed blocks at the foot of the cliff
  const talus: readonly (readonly [number, number, number, number, number, number, number])[] = [
    [-0.72, 0.1, -0.62, 0.21, 0.62, 0.17, 0.5], [-0.42, -0.1, -0.9, 0.15, 0.5, 0.13, 1.4],
    [0.34, 0.15, 0.88, 0.2, 0.6, 0.15, 2.3], [0.66, -0.12, 0.68, 0.14, 0.48, 0.16, 0.2], [-0.92, -0.15, 0.36, 0.13, 0.5, 0.17, 2.9],
  ];
  const sides: readonly (readonly [number, number, number, number])[] = [
    [4, 5, 7, 6], [1, 0, 2, 3], [5, 1, 3, 7], [0, 4, 6, 2], [6, 7, 3, 2],
  ];
  talus.forEach(([x, y, z, hx, hy, hz, turn], b) => {
    const corners: Vec3[] = range(8).map((i) => {
      const j = (axis: number): number => 0.72 + 0.5 * hash(b, i, axis);
      const [lx, lz] = [(i & 1 ? hx : -hx) * j(1), (i & 4 ? hz : -hz) * j(3)];
      return [
        x + lx * Math.cos(turn) + lz * Math.sin(turn),
        y + (i & 2 ? hy : -hy * 2) * j(2),
        z - lx * Math.sin(turn) + lz * Math.cos(turn),
      ];
    });
    sides.forEach((ids, f) => {
      const h = hash(b, f, 97);
      const rock = f === 4 ? lerp3(C.basaltWet, C.kelp, 0.7) : lerp3(C.basaltWet, C.basalt, 0.35);
      mb.face(ids.map((i) => item(corners, i)), shade(rock, 0.8 + h * 0.5), MAT.ROCK, [0.5, 0.5]);
    });
  });
  return mb.build();
}
