// Projectiles and floating battle debris:
// `cannonball` (also instanced for VFX puffs), `debris_plank`, `debris_crate`, `debris_barrel`.

import type { MegaBufMeshInput } from "@hull-lang/engine/core/mesh/codec";
import { createMeshBuilder, MAT } from "./geometry.ts";
import {
  add, C, hash, item, lerp, mul, PAINT_GAMMA, range, shade, unit, vary,
  type Basis, type Rgb, type Vec3,
} from "./math.ts";

export function buildCannonball(): MegaBufMeshInput {
  const mb = createMeshBuilder("cannonball", PAINT_GAMMA);
  const R = 0.35;
  const g = (1 + Math.sqrt(5)) / 2;
  const verts: Vec3[] = ([
    [-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g],
    [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1],
  ] as const).map((v) => unit(v));
  const faces: readonly (readonly [number, number, number])[] = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  // Split each icosahedron edge in three: 92 vertices, 180 triangles
  const N = 3;
  const ids = new Map<string, number>();
  const idAt = (c0: Vec3, c1: Vec3, c2: Vec3, i: number, j: number): number => {
    const p = add(add(mul(c0, i / N), mul(c1, j / N)), mul(c2, (N - i - j) / N));
    const key = `${Math.round(p[0] * 1e4)},${Math.round(p[1] * 1e4)},${Math.round(p[2] * 1e4)}`;
    const existing = ids.get(key);
    if (existing !== undefined) return existing;
    const n = unit(p);
    const id = mb.vert(mul(n, R), n, Math.atan2(n[2], n[0]) / 6.2832 + 0.5, n[1] * 0.5 + 0.5, vary(C.iron, 0.16, 51, ids.size), MAT.IRON);
    ids.set(key, id);
    return id;
  };
  for (const [k0, k1, k2] of faces) {
    const [c0, c1, c2] = [item(verts, k0), item(verts, k1), item(verts, k2)];
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N - i; j++) {
        mb.tri(idAt(c0, c1, c2, i + 1, j), idAt(c0, c1, c2, i, j + 1), idAt(c0, c1, c2, i, j));
        if (i + j < N - 1) mb.tri(idAt(c0, c1, c2, i + 1, j), idAt(c0, c1, c2, i + 1, j + 1), idAt(c0, c1, c2, i, j + 1));
      }
    }
  }
  return mb.build();
}

export function buildDebrisPlank(): MegaBufMeshInput {
  const mb = createMeshBuilder("debris_plank", PAINT_GAMMA);
  const LANES = 9;
  const [H, W] = [0.05, 0.2];
  const xs = range(LANES).map((i) => lerp(-W, W, i / (LANES - 1)));
  // Torn ends: alternating long and short splinters
  const end = (seed: number, sign: number): number[] =>
    xs.map((_, i) => sign * (i % 2 ? 0.98 + 0.16 * hash(seed, i) : 0.62 + 0.22 * hash(seed, i)));
  const [near, far] = [end(61, -1), end(67, 1)];
  const heart: Rgb = [204, 158, 98]; // fresh split wood
  const tone = (i: number, tip: boolean): Rgb => (tip ? heart : vary([146, 98, 56], 0.16, 62, i));
  for (const s of [1, -1]) {
    const row = (zs: readonly number[], k: number): Vec3[] =>
      xs.map((x, i) => [x, s * H * (k ? 0.45 : 1), item(zs, i) * (k ? 1 : 0.8)]);
    const rows = [row(near, 1), row(near, 0), row(far, 0), row(far, 1)];
    mb.grid(rows, (r, i) => shade(tone(i, r === 0 || r === 3), s > 0 ? 1 : 0.7), MAT.HULL, {
      flip: s > 0,
      uv: (r, i) => [r * 0.1, i * 0.11],
    });
    // Splinter end walls
    for (const [zs, dir] of [[near, -1], [far, 1]] as const) {
      if (s < 0) continue;
      const lip = (sy: number): Vec3[] => xs.map((x, i) => [x, sy * H * 0.45, item(zs, i)]);
      mb.grid([lip(-1), lip(1)], heart, MAT.HULL, { flip: dir < 0 });
    }
  }
  mb.bothSides((side) => {
    const lane = side > 0 ? LANES - 1 : 0;
    const [a, b] = [item(near, lane), item(far, lane)];
    mb.face(
      [[W, -H * 0.45, b], [W, -H, b * 0.8], [W, -H, a * 0.8], [W, -H * 0.45, a], [W, H * 0.45, a], [W, H, a * 0.8], [W, H, b * 0.8], [W, H * 0.45, b]],
      C.oak, MAT.HULL,
    );
  });
  // Iron straps and nail heads
  for (const z of [-0.36, 0.4]) {
    mb.box(0, 0, z, W + 0.018, H + 0.012, 0.055, C.iron, MAT.IRON);
    for (const x of [-0.12, 0.12]) {
      mb.at([x, H + 0.012, z], null, () => mb.lathe([[0, 0.026], [0.018, 0]], 5, C.ironLight, MAT.IRON));
    }
  }
  return mb.build();
}

export function buildDebrisCrate(): MegaBufMeshInput {
  const mb = createMeshBuilder("debris_crate", PAINT_GAMMA);
  const [S, F, D] = [0.53, 0.1, 0.06]; // half size, frame width, recess depth
  const axes: readonly Basis[] = [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
    [[0, 0, -1], [0, 1, 0], [1, 0, 0]], [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]], [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
  ];
  axes.forEach((basis, f) => {
    mb.at([0, 0, 0], basis, () => {
      const I = S - F;
      const corner = (r: number, z: number): readonly [Vec3, Vec3, Vec3, Vec3] => [[-r, -r, z], [r, -r, z], [r, r, z], [-r, r, z]];
      const [outer, lip, floor] = [corner(S, S), corner(I, S), corner(I, S - D)];
      for (const i of range(4)) {
        const j = (i + 1) % 4;
        mb.face([item(outer, i), item(outer, j), item(lip, j), item(lip, i)], vary(C.oakLight, 0.12, 71, f, i), MAT.HULL);
        mb.face([item(lip, i), item(lip, j), item(floor, j), item(floor, i)], shade(C.oakDark, 0.7), MAT.HULL);
      }
      // Recessed boards
      for (const k of range(3)) {
        const [y0, y1] = [lerp(-I, I, k / 3), lerp(-I, I, (k + 1) / 3)];
        mb.face([[-I, y0, S - D], [I, y0, S - D], [I, y1, S - D], [-I, y1, S - D]], shade(vary([172, 122, 68], 0.18, 73, f, k), 0.8), MAT.HULL);
      }
      // Crossed braces. The second lies 1 cm lower, so the joint does not z-fight.
      const w = 0.07;
      const e = I - 0.01;
      for (const [m, z] of [[1, S - 0.01], [-1, S - 0.02]] as const) {
        const baseQuad: readonly Vec3[] = [[-e, -e + w, z], [-e + w, -e, z], [e, e - w, z], [e - w, e, z]];
        const quad: Vec3[] = baseQuad.map(([x, y, h]) => [x * m, y, h]);
        const ccw = (pts: readonly Vec3[]): readonly Vec3[] => (m > 0 ? pts : [...pts].reverse());
        mb.face(ccw(quad), vary(C.oakLight, 0.1, 75, f, m), MAT.HULL);
        if (m < 0) continue;
        for (const [p, q] of [[1, 2], [3, 0]] as const) {
          const a = item(quad, p);
          const b = item(quad, q);
          mb.face(ccw([[a[0], a[1], S - D], [b[0], b[1], S - D], b, a]), shade(C.oak, 0.6), MAT.HULL);
        }
      }
    });
  });
  // Iron corner braces
  const c = 0.09;
  for (const [sx, sy, sz] of range(8).map((i): Vec3 => [i & 1 ? 1 : -1, i & 2 ? 1 : -1, i & 4 ? 1 : -1])) {
    const skip = (sx > 0 ? "x" : "X") + (sy > 0 ? "y" : "Y") + (sz > 0 ? "z" : "Z");
    const p = S + 0.018 - c;
    mb.box(sx * p, sy * p, sz * p, c, c, c, C.iron, MAT.IRON, skip);
  }
  return mb.build();
}

export function buildDebrisBarrel(): MegaBufMeshInput {
  const mb = createMeshBuilder("debris_barrel", PAINT_GAMMA);
  const STAVES = 10;
  const bulge = (y: number): number => 0.3 + 0.075 * (1 - (y / 0.5) ** 2);
  const ys = [-0.5, -0.24, 0.24, 0.5];
  const rim = (y: number, r: number, i: number): Vec3 => {
    const a = (i / STAVES) * Math.PI * 2;
    return [Math.cos(a) * r, y, Math.sin(a) * r];
  };
  for (const k of range(STAVES)) {
    const tone = vary([134, 82, 42], 0.2, 81, k);
    mb.grid(
      ys.map((y) => [rim(y, bulge(y), k), rim(y, bulge(y), k + 1)]),
      (r) => shade(tone, r === 1 || r === 2 ? 1.12 : 0.85),
      MAT.HULL,
      { flip: true, uv: (r, c) => [r * 0.06, (c - 0.25) * 0.2244] },
    );
  }
  // Iron hoops
  for (const y of [-0.42, -0.2, 0.2, 0.42]) {
    const r = (d: number): number => bulge(y + d) + 0.016;
    mb.lathe([[y - 0.045, r(-0.045) - 0.012], [y, r(0) + 0.006], [y + 0.045, r(0.045) - 0.012]], STAVES, C.iron, MAT.IRON);
  }
  // Recessed heads, with a brass bung on top
  for (const s of [1, -1]) {
    mb.at([0, 0, 0], s > 0 ? null : [[1, 0, 0], [0, -1, 0], [0, 0, -1]], () => {
      mb.lathe([[0.5, 0.3, C.oakLight], [0.5, 0.262, C.oakLight], [0.45, 0.262, C.oakDark], [0.45, 0, C.oak]], STAVES, C.oak, MAT.HULL);
    });
  }
  mb.at([0.1, 0.45, 0.04], null, () => mb.lathe([[0, 0.05], [0.03, 0.042], [0.03, 0]], 6, C.brass, MAT.GILT));
  return mb.build();
}
