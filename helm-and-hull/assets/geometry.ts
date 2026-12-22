// Indexed procedural mesh builder and material IDs for HELM & HULL.
// Supports flat faces, boxes, smooth grids, lathes, parallel-transported tubes,
// hierarchical coordinate frames, mirror-symmetry, and ship-class masks.

import type { MegaBufMeshInput } from "@hull-lang/engine/core/mesh/codec";
import {
  add, clamp, cross, dot, hypot3, item, mul, packRgba8, polygonNormal, range,
  sub, triPlanarUv, unit, type Basis, type Rgb, type Vec2, type Vec3,
} from "./math.ts";

export const MAT_DECK = 0;
export const MAT_HULL = 1;
export const MAT_TAR = 2;
export const MAT_CLOTH = 3;
export const MAT_IRON = 4;
export const MAT_ROCK = 5;
export const MAT_GLASS = 6;
export const MAT_TEAM = 7;
export const MAT_GILT = 8;

/** Material IDs. ships.wgsl switches on the same numbers. */
export const MAT = {
  DECK: MAT_DECK,
  HULL: MAT_HULL,
  TAR: MAT_TAR,
  CLOTH: MAT_CLOTH,
  IRON: MAT_IRON,
  ROCK: MAT_ROCK,
  GLASS: MAT_GLASS,
  TEAM: MAT_TEAM,
  GILT: MAT_GILT,
} as const;

export type MatId = (typeof MAT)[keyof typeof MAT];

export type LatheProfilePoint = readonly [number, number] | readonly [number, number, Rgb];

export interface GridOptions {
  readonly flip?: boolean;
  readonly uv?: (r: number, c: number) => Vec2;
  readonly anchor?: ((r: number, c: number) => Vec2) | null;
}

export interface TubeOptions {
  readonly caps?: boolean;
  readonly uvs?: readonly Vec2[] | null;
  readonly anchors?: readonly Vec2[] | null;
}

export interface MeshBuilder {
  vert(p: Vec3, n: Vec3, u: number, v: number, rgb: Rgb, mat: MatId, anchor?: Vec2 | null): number;
  tri(a: number, b: number, c: number): void;
  face(pts: readonly Vec3[], rgb: Rgb | readonly Rgb[], mat: MatId, uvScale?: Vec2): void;
  box(cx: number, cy: number, cz: number, hx: number, hy: number, hz: number, rgb: Rgb, mat: MatId, skip?: string): void;
  grid(rows: readonly (readonly Vec3[])[], rgb: Rgb | ((r: number, c: number) => Rgb), mat: MatId, opts?: GridOptions): void;
  lathe(profile: readonly LatheProfilePoint[], segs: number, rgb: Rgb, mat: MatId): void;
  tube(path: readonly Vec3[], radii: number | readonly number[], segs: number, rgb: Rgb | ((j: number) => Rgb), mat: MatId, opts?: TubeOptions): void;
  at(o: Vec3, axes: Basis | null, fn: () => void): void;
  bothSides(fn: (side: 1 | -1) => void): void;
  forClasses(mask: number, fn: () => void): void;
  pushTri(a: Vec3, b: Vec3, c: Vec3, rgba: Rgb, matId?: MatId, uvScale?: number): void;
  build(): MegaBufMeshInput;
}

interface Frame {
  readonly o: Vec3;
  readonly X: Vec3;
  readonly Y: Vec3;
  readonly Z: Vec3;
}

function isRgbList(rgb: Rgb | readonly Rgb[]): rgb is readonly Rgb[] {
  return Array.isArray(rgb[0]);
}

export function createMeshBuilder(name: string, gamma = 1): MeshBuilder {
  const pos: number[] = [];
  const norm: number[] = [];
  const uvm: number[] = []; // u, v, material
  const colors: number[] = []; // packed u32; never routed through a JS number as a float
  const idx: number[] = [];
  let classMask = 0; // mesh_norm.w for vertices without a sail anchor
  let frame: Frame | null = null;
  let mirrored = false; // reflect X; winding is swapped to stay CCW-outward

  const rotate = (n: Vec3): Vec3 =>
    frame ? add(add(mul(frame.X, n[0]), mul(frame.Y, n[1])), mul(frame.Z, n[2])) : [n[0], n[1], n[2]];

  function vert(p: Vec3, n: Vec3, u: number, v: number, rgb: Rgb, mat: MatId, anchor: Vec2 | null = null): number {
    const q = frame ? add(rotate(p), frame.o) : p;
    const m = unit(rotate(n));
    const s = mirrored ? -1 : 1;
    pos.push(q[0] * s, q[1], q[2], anchor ? anchor[0] : 1.0);
    norm.push(m[0] * s, m[1], m[2], anchor ? anchor[1] : classMask);
    const b = (c: number): number => Math.round(255 * clamp(c / 255, 0, 1) ** gamma);
    uvm.push(u, v, mat);
    colors.push(packRgba8(b(rgb[0]), b(rgb[1]), b(rgb[2])));
    return pos.length / 4 - 1;
  }

  const at4 = (i: number): Vec3 => [pos[i * 4] ?? 0, pos[i * 4 + 1] ?? 0, pos[i * 4 + 2] ?? 0];

  function tri(a: number, b: number, c: number): void {
    const pa = at4(a);
    const area = hypot3(cross(sub(at4(b), pa), sub(at4(c), pa)));
    if (area < 1e-7) return; // collapsed at a pole or at the stem
    if (mirrored) idx.push(a, c, b);
    else idx.push(a, b, c);
  }

  function face(pts: readonly Vec3[], rgb: Rgb | readonly Rgb[], mat: MatId, uvScale: Vec2 = [0.25, 1]): void {
    const n = unit(polygonNormal(pts));
    const p0 = item(pts, 0);
    const p1 = item(pts, 1);
    const p2 = item(pts, 2);
    const long = hypot3(sub(p1, p0)) >= hypot3(sub(p2, p1));
    const e = unit(long ? sub(p1, p0) : sub(p2, p1));
    const f = cross(n, e);
    const perCorner = isRgbList(rgb);
    const ids = pts.map((p, i) => {
      const d = sub(p, p0);
      return vert(p, n, dot(d, e) * uvScale[0], dot(d, f) * uvScale[1], perCorner ? item(rgb, i) : rgb, mat);
    });
    for (let i = 1; i < ids.length - 1; i++) tri(item(ids, 0), item(ids, i), item(ids, i + 1));
  }

  function box(
    cx: number, cy: number, cz: number,
    hx: number, hy: number, hz: number,
    rgb: Rgb, mat: MatId, skip = "",
  ): void {
    const [x0, x1, y0, y1, z0, z1] = [cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz];
    if (!skip.includes("Z")) face([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], rgb, mat);
    if (!skip.includes("z")) face([[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]], rgb, mat);
    if (!skip.includes("X")) face([[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]], rgb, mat);
    if (!skip.includes("x")) face([[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], rgb, mat);
    if (!skip.includes("Y")) face([[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]], rgb, mat);
    if (!skip.includes("y")) face([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], rgb, mat);
  }

  function grid(
    rows: readonly (readonly Vec3[])[],
    rgb: Rgb | ((r: number, c: number) => Rgb),
    mat: MatId,
    opts: GridOptions = {},
  ): void {
    const flip = opts.flip ?? false;
    const uv = opts.uv ?? ((r: number, c: number): Vec2 => [c * 0.25, r * 0.25]);
    const anchor = opts.anchor ?? null;
    const R = rows.length;
    const K = item(rows, 0).length;
    const acc: Vec3[][] = rows.map((row) => row.map(() => [0, 0, 0]));
    const quadTris = (r: number, c: number): readonly [readonly [Vec2, Vec2, Vec2], readonly [Vec2, Vec2, Vec2]] => [
      [[r, c], [r, c + 1], [r + 1, c + 1]],
      [[r, c], [r + 1, c + 1], [r + 1, c]],
    ];
    for (let r = 0; r < R - 1; r++) {
      for (let c = 0; c < K - 1; c++) {
        for (const t of quadTris(r, c)) {
          const a = item(item(rows, t[0][0]), t[0][1]);
          const b = item(item(rows, t[1][0]), t[1][1]);
          const d = item(item(rows, t[2][0]), t[2][1]);
          const n = mul(cross(sub(b, a), sub(d, a)), flip ? -1 : 1);
          for (const [i, j] of t) {
            const accRow = item(acc, i);
            accRow[j] = add(item(accRow, j), n);
          }
        }
      }
    }
    const ids = rows.map((row, r) =>
      row.map((p, c) => {
        const [u, v] = uv(r, c);
        const col = typeof rgb === "function" ? rgb(r, c) : rgb;
        return vert(p, item(item(acc, r), c), u, v, col, mat, anchor ? anchor(r, c) : null);
      }),
    );
    for (let r = 0; r < R - 1; r++) {
      for (let c = 0; c < K - 1; c++) {
        for (const t of quadTris(r, c)) {
          const a = item(item(ids, t[0][0]), t[0][1]);
          const b = item(item(ids, t[1][0]), t[1][1]);
          const d = item(item(ids, t[2][0]), t[2][1]);
          if (flip) tri(a, d, b);
          else tri(a, b, d);
        }
      }
    }
  }

  function lathe(profile: readonly LatheProfilePoint[], segs: number, rgb: Rgb, mat: MatId): void {
    const slopes: Vec2[] = [];
    for (let j = 0; j < profile.length - 1; j++) {
      const p0 = item(profile, j);
      const p1 = item(profile, j + 1);
      const dy = p1[0] - p0[0];
      const dr = p1[1] - p0[1];
      const l = Math.hypot(dy, dr) || 1;
      slopes.push([dy / l, -dr / l]);
    }
    const ring = (j: number, n2: Vec2): number[] => {
      const pt = item(profile, j);
      const [y, r] = [pt[0], pt[1]];
      const c = pt[2] ?? rgb;
      if (r === 0) return Array<number>(segs).fill(vert([0, y, 0], [0, Math.sign(n2[1]) || 1, 0], y * 0.25, 0, c, mat));
      return range(segs).map((i) => {
        const a = (i / segs) * Math.PI * 2;
        const ca = Math.cos(a);
        const sa = Math.sin(a);
        return vert([ca * r, y, sa * r], [ca * n2[0], n2[1], sa * n2[0]], y * 0.25, Math.abs(1 - (2 * i) / segs) * 0.45, c, mat);
      });
    };
    let lower = ring(0, item(slopes, 0));
    for (let j = 0; j < slopes.length; j++) {
      const cur = item(slopes, j);
      const next = slopes[j + 1];
      const hard = !next || cur[0] * next[0] + cur[1] * next[1] < 0.64;
      const upper = ring(j + 1, hard || !next ? cur : [cur[0] + next[0], cur[1] + next[1]]);
      for (let i = 0; i < segs; i++) {
        const k = (i + 1) % segs;
        tri(item(lower, i), item(upper, i), item(upper, k));
        tri(item(lower, i), item(upper, k), item(lower, k));
      }
      lower = hard && next ? ring(j + 1, next) : upper;
    }
  }

  function copyVert(p: Vec3, n: Vec3, rgb: Rgb, mat: MatId): number {
    const m = rotate(n);
    const saved = frame;
    frame = null;
    const id = vert(p, m, 0, 0, rgb, mat);
    frame = saved;
    return id;
  }

  function tube(
    path: readonly Vec3[],
    radii: number | readonly number[],
    segs: number,
    rgb: Rgb | ((j: number) => Rgb),
    mat: MatId,
    opts: TubeOptions = {},
  ): void {
    const caps = opts.caps ?? false;
    const uvs = opts.uvs ?? null;
    const anchors = opts.anchors ?? null;
    const last = path.length - 1;
    const radius = (j: number): number => (typeof radii === "number" ? radii : item(radii, j));
    const closed = hypot3(sub(item(path, 0), item(path, last))) < 1e-6;
    let nrm: Vec3 | null = null;
    const rings = path.map((p, j) => {
      const next = j < last ? j + 1 : closed ? 1 : last;
      const prev = j > 0 ? j - 1 : closed ? last - 1 : 0;
      const t = unit(sub(item(path, next), item(path, prev)));
      const seed: Vec3 = nrm ?? (Math.abs(t[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0]);
      nrm = unit(sub(seed, mul(t, dot(seed, t))));
      const bin = cross(t, nrm);
      const nrmCur = nrm;
      const pts = range(segs).map((i) => {
        const a = ((i + 0.5) / segs) * Math.PI * 2;
        return add(mul(nrmCur, Math.cos(a)), mul(bin, Math.sin(a)));
      });
      const col = typeof rgb === "function" ? rgb(j) : rgb;
      const anchor = anchors ? (anchors[j] ?? null) : null;
      return pts.map((d, i) => {
        const [u, v] = uvs ? item(uvs, j) : [j * 0.12, Math.abs(1 - (2 * i) / segs) * 0.45];
        return vert(add(p, mul(d, radius(j))), d, u, v, col, mat, anchor);
      });
    });
    for (let j = 0; j < last; j++) {
      const r0 = item(rings, j);
      const r1 = item(rings, j + 1);
      for (let i = 0; i < segs; i++) {
        const k = (i + 1) % segs;
        tri(item(r0, i), item(r0, k), item(r1, k));
        tri(item(r0, i), item(r1, k), item(r1, i));
      }
    }
    if (caps) {
      for (const j of [0, last]) {
        const t = unit(j === 0 ? sub(item(path, 0), item(path, 1)) : sub(item(path, last), item(path, last - 1)));
        const col = typeof rgb === "function" ? rgb(j) : rgb;
        const ids = item(rings, j).map((id) => {
          const p = at4(id);
          return copyVert(mirrored ? [-p[0], p[1], p[2]] : p, t, col, mat);
        });
        for (let i = 1; i < segs - 1; i++) {
          if (j === 0) tri(item(ids, 0), item(ids, i + 1), item(ids, i));
          else tri(item(ids, 0), item(ids, i), item(ids, i + 1));
        }
      }
    }
  }

  function at(o: Vec3, axes: Basis | null, fn: () => void): void {
    const saved = frame;
    const [X, Y, Z]: Basis = axes ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const origin = saved ? add(rotate(o), saved.o) : o;
    frame = { o: origin, X: rotate(X), Y: rotate(Y), Z: rotate(Z) };
    fn();
    frame = saved;
  }

  function bothSides(fn: (side: 1 | -1) => void): void {
    fn(1);
    mirrored = true;
    fn(-1);
    mirrored = false;
  }

  function forClasses(mask: number, fn: () => void): void {
    classMask = mask;
    fn();
    classMask = 0;
  }

  function pushTri(a: Vec3, b: Vec3, c: Vec3, rgba: Rgb, matId: MatId = MAT.DECK, uvScale = 0.25): void {
    const n = unit(cross(sub(b, a), sub(c, a)));
    const ids = [a, b, c].map((p) => {
      const [u, v] = triPlanarUv(p[0], p[1], p[2], n[0], n[1], n[2], uvScale);
      return vert(p, n, u, v, rgba, matId);
    });
    idx.push(item(ids, 0), item(ids, 1), item(ids, 2));
  }

  return {
    vert, tri, face, box, grid, lathe, tube, at, bothSides, forClasses, pushTri,
    build(): MegaBufMeshInput {
      const uvsColors = new Float32Array(colors.length * 4);
      const words = new Uint32Array(uvsColors.buffer);
      for (let i = 0; i < colors.length; i++) {
        uvsColors[i * 4] = uvm[i * 3] ?? 0;
        uvsColors[i * 4 + 1] = uvm[i * 3 + 1] ?? 0;
        words[i * 4 + 2] = colors[i] ?? 0;
        uvsColors[i * 4 + 3] = uvm[i * 3 + 2] ?? 0;
      }
      return {
        name,
        positions: new Float32Array(pos),
        normals: new Float32Array(norm),
        uvsColors,
        indices: new Uint32Array(idx),
      };
    },
  };
}
