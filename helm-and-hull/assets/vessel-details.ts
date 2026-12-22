// Ornamental ship architecture: stern gallery, quarter galleries, lanterns,
// arched windows, beakhead with figurehead & bowsprit, and broadside gunports.

import { MAT, type MeshBuilder } from "./geometry.ts";
import {
  add, basisAlongY, C, cross, hash, item, lerp, lerp3, mul, range, shade, sub, unit, vary,
  type Basis, type Rgb, type Vec2, type Vec3,
} from "./math.ts";
import {
  aftRailY, bowspritY, BREAK_Z, EVERY_CLASS, GUN_HIGH, GUN_LOW, GUN_STATIONS, GUN_Y,
  halfBreadth, hullAtZ, PORT, sternZ,
} from "./hull-lines.ts";

/**
 * Arched, mullioned window facing local +Z. The panes sit 5 cm behind a gilt bezel, and each window
 * burns at its own strength.
 */
export function archWindow(mb: MeshBuilder, o: Vec3, axes: Basis, hw: number, hh: number, seed: number): void {
  mb.at(o, axes, () => {
    const arch: readonly Vec2[] = [[-1, -1], [1, -1], [1, 0.4], [0.72, 0.8], [0, 1], [-0.72, 0.8], [-1, 0.4]];
    const at = (grow: number, z: number): Vec3[] => arch.map(([x, y]) => [x * (hw + grow), y * (hh + grow), z]);
    const loop = (pts: readonly Vec3[]): Vec3[] => [...pts, item(pts, 0)];
    mb.grid([loop(at(0.055, 0)), loop(at(0.035, 0.075)), loop(at(0, 0.055))], C.gold, MAT.GILT);
    const lamp = 0.78 + 0.22 * hash(seed, 5);
    mb.face(at(0.01, 0.012), arch.map(([, y]) => shade(lerp3(C.amber, C.amberHot, 0.5 - y / 2), lamp)), MAT.GLASS);
    const strip = (x0: number, y0: number, x1: number, y1: number): void =>
      mb.face([[x0, y0, 0.05], [x1, y0, 0.05], [x1, y1, 0.05], [x0, y1, 0.05]], C.oakBlack, MAT.TAR);
    strip(-0.013, -hh, 0.013, hh);
    for (const y of [-0.3, 0.36]) strip(-hw, hh * y - 0.013, hw, hh * y + 0.013);
  });
}

/** Iron post, gilt base, cap, and ribs. Only the panes between the ribs are GLASS. */
function lantern(mb: MeshBuilder, o: Vec3, s: number): void {
  mb.at(o, null, () => {
    mb.tube([[0, -0.05, 0], [0, 0.2 * s, 0]], 0.035 * s, 4, C.iron, MAT.IRON);
    mb.lathe([[0.17 * s, 0.05 * s], [0.27 * s, 0.14 * s]], 6, C.gold, MAT.GILT);
    const pane: readonly Vec2[] = [[0.26, 0.11], [0.4, 0.165], [0.56, 0.14]];
    mb.lathe(pane.map(([y, r], j) => [y * s, r * s, j === 1 ? C.amberHot : C.amber] as const), 6, C.amber, MAT.GLASS);
    for (const i of range(6)) {
      const a = (i / 6) * Math.PI * 2;
      const rib = (da: number): Vec3[] =>
        pane.map(([y, r]) => [Math.cos(a + da) * (r * s + 0.012), y * s, Math.sin(a + da) * (r * s + 0.012)]);
      mb.grid([rib(-0.14), rib(0.14)], C.gold, MAT.GILT);
    }
    mb.lathe([[0.55 * s, 0.19 * s], [0.66 * s, 0.1 * s], [0.72 * s, 0.03 * s], [0.84 * s, 0]], 6, C.gold, MAT.GILT);
  });
}

/** Faceted bay window on the quarter, with a tapered foot and roof. Built to starboard. */
function quarterGallery(mb: MeshBuilder): void {
  const hullX = (z: number, y: number): number => hullAtZ(z, y, 0.02)[0];
  const plan: readonly Vec2[] = [[-5.28, 0], [-5.08, 0.3], [-4.5, 0.3], [-4.22, 0]];
  const ring = (y: number, k: number): Vec3[] => plan.map(([z, out]) => [hullX(z, y) + out * k, y, z]);
  const levels = [ring(1.18, 0.04), ring(1.66, 1), ring(1.82, 1), ring(2.42, 0.96), ring(2.56, 1.12), ring(3.02, 0.06)];
  const tones: readonly (Rgb | null)[] = [C.goldDark, C.paint, null, C.gold, C.paint];
  for (const s of range(3)) {
    for (let l = 0; l < levels.length - 1; l++) {
      const low = item(levels, l);
      const high = item(levels, l + 1);
      const quad: readonly [Vec3, Vec3, Vec3, Vec3] = [item(low, s + 1), item(low, s), item(high, s), item(high, s + 1)];
      const tone = tones[l] ?? null;
      const lit = tone === null;
      mb.face(
        quad,
        lit ? [C.amber, C.amber, C.amberHot, C.amberHot] : tone,
        lit ? MAT.GLASS : l === 3 || l === 0 ? MAT.GILT : MAT.TAR,
      );
      if (!lit) continue;
      const n = unit(cross(sub(quad[1], quad[0]), sub(quad[2], quad[0])));
      const q: readonly [Vec3, Vec3, Vec3, Vec3] = [
        add(quad[0], mul(n, 0.015)),
        add(quad[1], mul(n, 0.015)),
        add(quad[2], mul(n, 0.015)),
        add(quad[3], mul(n, 0.015)),
      ];
      const bar = (a0: number, a1: number, b0: number, b1: number): void =>
        mb.face([lerp3(q[0], q[1], a0), lerp3(q[0], q[1], a1), lerp3(q[3], q[2], b1), lerp3(q[3], q[2], b0)], C.gold, MAT.GILT);
      bar(0, 0.1, 0, 0.1);
      bar(0.46, 0.54, 0.46, 0.54);
      bar(0.9, 1, 0.9, 1);
      const [l0, r0] = [lerp3(q[0], q[3], 0.52), lerp3(q[1], q[2], 0.52)];
      const [l1, r1] = [lerp3(q[0], q[3], 0.58), lerp3(q[1], q[2], 0.58)];
      mb.face([l0, r0, r1, l1].map((p) => add(p, mul(n, 0.008))), C.gold, MAT.GILT);
    }
  }
}

export function buildStern(mb: MeshBuilder): void {
  const topY = aftRailY(-5.42);
  // Transom. Hard horizontal courses share the strake heights.
  const ys = [-1.3, -0.4, 0.35, 0.895, 0.93, 1.45, topY] as const;
  const cols: readonly Rgb[] = [C.weed, C.tar, C.oakDark, C.oakBlack, C.band, C.paint];
  const edge = (y: number): Vec3 => [halfBreadth(0, y) + 0.055, y, sternZ(y) - 0.01]; // overlaps the plank ends
  for (let i = 0; i < ys.length - 1; i++) {
    const a = edge(item(ys, i));
    const b = edge(item(ys, i + 1));
    const col = item(cols, i);
    mb.face([a, [-a[0], a[1], a[2]], [-b[0], b[1], b[2]], b], col, col === C.oakDark || col === C.band ? MAT.HULL : MAT.TAR);
  }

  // Gallery: stepped sill, five lit windows, gilt pilasters, cornice. Local +Z faces astern.
  const aft: Basis = [[-1, 0, 0], [0, 1, 0], [0, 0, -1]];
  const zAt = (y: number): number => sternZ(y) - 0.02;
  mb.box(0, 1.6, zAt(1.6) - 0.06, 1.62, 0.07, 0.17, C.gold, MAT.GILT, "Z");
  mb.box(0, 1.46, zAt(1.46) - 0.02, 1.52, 0.07, 0.1, C.oakBlack, MAT.TAR, "Z");
  mb.box(0, 2.66, zAt(2.66) - 0.05, 1.47, 0.06, 0.13, C.gold, MAT.GILT, "Z");
  for (const i of range(5)) archWindow(mb, [(i - 2) * 0.53, 2.13, zAt(2.13) - 0.03], aft, 0.175, 0.36, i);
  for (const i of range(6)) mb.box((i - 2.5) * 0.53, 2.13, zAt(2.13) - 0.05, 0.05, 0.46, 0.08, C.gold, MAT.GILT, "Zy");
  // Carved bosses on the counter
  for (const i of range(5)) {
    mb.at([(i - 2) * 0.56, 1.2, zAt(1.2)], [[1, 0, 0], [0, 0, -1], [0, 1, 0]], () =>
      mb.lathe([[0, 0.13], [0.06, 0.1], [0.09, 0]], 6, C.gold, MAT.GILT));
  }

  // Gilt quoins close the corner between the transom and the quarterdeck sides
  mb.bothSides(() => mb.box(halfBreadth(0, 2.95) + 0.01, 2.96, -5.45, 0.08, 0.27, 0.1, C.gold, MAT.GILT, "y"));

  // Arched taffrail with a gilt edge
  const w = halfBreadth(0, topY) + 0.06;
  const arch: Vec2[] = range(13).map((i) => {
    const s = lerp(-1, 1, i / 12);
    return [s * w, topY + 0.12 + 0.62 * Math.cos((s * Math.PI) / 2) ** 0.8 + 0.1 * Math.cos(s * Math.PI * 3) * (1 - s * s)];
  });
  const [zo, zi] = [-5.52, -5.36];
  const base = topY - 0.04;
  const strip = (za: number, zb: number, inset: number): readonly [Vec3[], Vec3[]] => [
    arch.map(([x, y]) => [x * inset, y * inset + base * (1 - inset), za]),
    arch.map(([x]) => [x * inset, base, zb]),
  ];
  const [backTop, backLow] = strip(zo, zo, 1);
  const [frontTop, frontLow] = strip(zi, zi, 1);
  mb.grid([backTop, backLow], C.paint, MAT.TAR);
  mb.grid([frontTop, frontLow], C.oak, MAT.HULL, { flip: true });
  const lift = (row: readonly Vec3[], z: number): Vec3[] => row.map(([x, y]) => [x * 1.03, y + 0.045, z]);
  const [eo, ei] = [lift(backTop, zo - 0.05), lift(backTop, zi + 0.05)];
  const drop: Vec3[] = eo.map(([x, y, z]) => [x * 0.95, y - 0.11, z]);
  const dropIn: Vec3[] = ei.map(([x, y, z]) => [x * 0.95, y - 0.11, z]);
  mb.grid([ei, eo], C.gold, MAT.GILT);
  mb.grid([eo, drop], C.gold, MAT.GILT);
  mb.grid([ei, dropIn], C.goldDark, MAT.GILT, { flip: true });

  // Sunburst crest
  mb.at([0, topY + 0.29, zo - 0.03], aft, () => {
    for (const i of range(10)) {
      const a = (i / 10) * Math.PI * 2;
      const p = (t: number, r: number, z: number): Vec3 => [Math.sin(t) * r, Math.cos(t) * r, z];
      const r = i % 2 === 0 ? 0.36 : 0.25;
      mb.face([p(a, r, 0), p(a - 0.3, 0.12, 0.0), [0, 0, 0.09]], C.gold, MAT.GILT);
      mb.face([p(a, r, 0), [0, 0, 0.09], p(a + 0.3, 0.12, 0.0)], C.goldDark, MAT.GILT);
    }
    // Medallion ring behind the rays
    const ring = (r: number, z: number): Vec3[] =>
      range(17).map((i) => [Math.cos((i / 16) * Math.PI * 2) * r, Math.sin((i / 16) * Math.PI * 2) * r, z]);
    mb.grid([ring(0.44, 0), ring(0.4, 0.05), ring(0.35, 0)], C.gold, MAT.GILT);
    mb.at([0, 0, 0.03], [[1, 0, 0], [0, 0, 1], [0, -1, 0]], () =>
      mb.lathe([[0, 0.12], [0.08, 0.09], [0.12, 0]], 8, C.amberHot, MAT.GILT));
  });

  lantern(mb, [0, topY + 0.74, -5.46], 1.2);
  mb.bothSides(() => {
    lantern(mb, [w * 0.88, topY + 0.27, -5.46], 0.9);
    quarterGallery(mb);
  });
}

export function buildBeakhead(mb: MeshBuilder): void {
  // Knee of the head: tapering bracket that carries the figurehead
  const tips: readonly (readonly [number, number, number, number])[] = [
    [5.85, 0.75, 2.42, 0.1], [6.35, 1.35, 2.5, 0.09], [6.9, 1.82, 2.62, 0.075], [7.45, 2.2, 2.8, 0.06],
  ];
  mb.bothSides(() => {
    mb.grid(
      [tips.map(([z, lo, , w]): Vec3 => [w, lo, z]), tips.map(([z, , hi, w]): Vec3 => [w, hi, z])],
      (r) => (r ? C.oak : C.oakDark),
      MAT.HULL,
      { flip: true },
    );
  });
  const across = (k: 1 | 2): readonly [Vec3[], Vec3[]] => [
    tips.map((t): Vec3 => [-t[3], t[k], t[0]]),
    tips.map((t): Vec3 => [t[3], t[k], t[0]]),
  ];
  mb.grid(across(1), C.gold, MAT.GILT, { flip: true });
  mb.grid(across(2), C.gold, MAT.GILT);

  mb.bothSides(() => {
    // Sweeping head rails
    for (const [y0, y1, sag] of [[2.62, 2.72, 0.16], [1.95, 2.42, 0.2]] as const) {
      const start = hullAtZ(4.85, y0, 0.05);
      mb.tube(range(6).map((i): Vec3 => {
        const t = i / 5;
        const p = lerp3(start, [0.08, y1, 7.35], t);
        return [p[0] + Math.sin(t * Math.PI) * 0.2, p[1] - Math.sin(t * Math.PI) * sag, p[2]];
      }), 0.05, 4, C.gold, MAT.GILT);
    }
    // Trailboard scrolls
    for (const [z, y, r] of [[5.55, 2.2, 0.17], [6.35, 1.95, 0.13]] as const) {
      const x = z < 6 ? hullAtZ(z, y, 0.02)[0] : 0.09;
      mb.at([x, y, z], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], () =>
        mb.lathe([[0, r], [0.06, r * 0.65], [0.1, 0]], 6, C.gold, MAT.GILT));
    }
    // Cathead and anchor
    const root = hullAtZ(4.55, 2.62, -0.1);
    const head: Vec3 = [root[0] + 0.75, 2.82, 4.85];
    mb.tube([root, head], 0.085, 4, C.oakDark, MAT.HULL, { caps: true });
    const drop: Vec3 = [head[0] - 0.04, 2.45, head[2]];
    mb.tube([[head[0] - 0.04, 2.8, head[2]], drop], 0.025, 3, C.ropeTar, MAT.DECK);
    mb.at([drop[0], drop[1] - 0.5, drop[2]], null, () => {
      mb.tube([[0, 0.5, 0], [0, -0.42, 0]], [0.035, 0.055], 5, C.iron, MAT.IRON);
      mb.tube([[-0.3, 0.32, 0], [0, 0.32, 0], [0.3, 0.32, 0]], 0.045, 4, C.oakDark, MAT.HULL, { caps: true });
      mb.tube(
        [[0, -0.05, -0.42], [0, -0.32, -0.27], [0, -0.43, 0], [0, -0.32, 0.27], [0, -0.05, 0.42]],
        [0.02, 0.055, 0.065, 0.055, 0.02], 4, C.iron, MAT.IRON,
      );
    });
    // Figurehead wing: three gilt feathers swept back beside the stem
    const feathers: readonly (readonly [Vec3, number, number])[] = [
      [[0.5, 3.06, 6.35], 2.9, 0.1], [[0.46, 2.82, 6.5], 2.8, 0.09], [[0.36, 2.6, 6.75], 2.7, 0.08],
    ];
    for (const [tip, wingRoot, w] of feathers) {
      const from: Vec3 = [0.07, wingRoot, 7.62];
      const mid = add(lerp3(from, tip, 0.55), [0.07, 0.05, 0]);
      const low: Vec3 = [mid[0], mid[1] - w, mid[2]];
      const high: Vec3 = [mid[0], mid[1] + w, mid[2]];
      const vane: readonly Vec3[] = [[from[0], from[1] - w, from[2]], low, high, [from[0], from[1] + w * 0.6, from[2]]];
      for (const part of [vane, [low, tip, high]] as const) {
        mb.face([...part].reverse(), C.gold, MAT.GILT);
        mb.face(part.map((p): Vec3 => [p[0] - 0.02, p[1], p[2]]), C.goldDark, MAT.GILT);
      }
    }
  });

  // Figurehead torso and head, leaning out under the bowsprit
  mb.tube(
    [[0, 2.2, 7.3], [0, 2.45, 7.5], [0, 2.68, 7.62], [0, 2.88, 7.72], [0, 2.99, 7.8]],
    [0.05, 0.12, 0.1, 0.15, 0.055], 7, C.gold, MAT.GILT,
  );
  mb.at([0, 2.97, 7.83], null, () => mb.lathe([[0, 0.04], [0.06, 0.1], [0.14, 0.1], [0.21, 0]], 7, C.gold, MAT.GILT));

  // Bowsprit with iron bands
  const spar: Vec3[] = [4.7, 6, 7.5, 9, 10.44].map((z) => [0, bowspritY(z), z]);
  mb.tube(spar, [0.18, 0.18, 0.155, 0.12, 0.08], 8, (j) => vary(C.oakLight, 0.08, 41, j), MAT.HULL, { caps: true });
  const along = basisAlongY([0, 0.3, 1]);
  for (const [z, r] of [[6.4, 0.2], [8.0, 0.17], [9.6, 0.13]] as const) {
    mb.at([0, bowspritY(z), z], along, () => mb.lathe([[-0.07, r], [0.07, r]], 8, C.iron, MAT.IRON));
  }
}

export function buildGuns(mb: MeshBuilder): void {
  const { hw, hh } = PORT;
  const rect = (w: number, h: number, z: number): Vec3[] => [[-w, -h, z], [w, -h, z], [w, h, z], [-w, h, z], [-w, -h, z]];
  const shadeSteps = [1.1, 0.96, 0.78] as const;
  mb.bothSides((side) => {
    GUN_STATIONS.forEach(({ z, classes }, k) => {
      const p = hullAtZ(z, GUN_Y);
      const fwd = unit(sub(hullAtZ(z + 0.2, GUN_Y), hullAtZ(z - 0.2, GUN_Y)));
      const up: Vec3 = [0, 1, 0];
      const gun = (): void => mb.at(p, [mul(fwd, -1), up, unit(cross(up, fwd))], () => {
        // Gilt frame, tarred reveal, and the dark gun deck 14 cm behind the planking
        mb.grid([rect(hw + 0.06, hh + 0.05, -0.05), rect(hw + 0.045, hh + 0.035, 0.07), rect(hw - 0.01, hh - 0.01, 0.055)], C.gold, MAT.GILT);
        mb.grid([rect(hw - 0.01, hh - 0.01, 0.055), rect(hw - 0.01, hh - 0.01, -0.14)], (r) => (r ? C.ironDark : C.oakBlack), MAT.TAR);
        mb.face(rect(hw, hh, -0.13).slice(0, 4), C.ironDark, MAT.DECK);
        // Raised lid: hinged at the head of the port, red inner face
        mb.at([0, hh + 0.05, 0.07], [[1, 0, 0], [0, 0.42, 0.907], [0, -0.907, 0.42]], () => {
          const lid: Vec2[] = rect(hw + 0.03, 0.17, 0).slice(0, 4).map(([x, y]) => [x, y + 0.17]);
          const at = (dz: number): Vec3[] => lid.map(([x, y]) => [x, y, dz]);
          const [upper, under] = [at(-0.025), at(0.025)];
          mb.face([...upper].reverse(), C.oakDark, MAT.HULL);
          mb.face(under, [104, 20, 15], MAT.HULL);
          mb.face([item(under, 3), item(under, 2), item(upper, 2), item(upper, 3)], C.oakBlack, MAT.TAR);
        });
        // Barrel along +Z (outboard): chase, muzzle swell, bore
        const run = (zs: readonly number[]): Vec3[] => zs.map((d) => [0, 0.05 * d, d]);
        mb.tube(run([-0.13, 0.42, 0.47, 0.55]), [0.12, 0.092, 0.13, 0.118], 6, C.iron, MAT.IRON);
        mb.at([0, 0.027, 0.55], [[1, 0, 0], [0, 0, 1], [0, -1, 0]], () =>
          mb.lathe([[0, 0.118, C.ironLight], [-0.05, 0, [0, 0, 0]]], 6, C.iron, MAT.IRON));
        if (z < BREAK_Z) return; // the quarterdeck hides the rest
        mb.tube(run([-0.82, -0.7, -0.15]), [0.03, 0.15, 0.13], 6, C.iron, MAT.IRON);
        mb.box(0, -0.2, -0.5, 0.17, 0.12, 0.32, C.oak, MAT.HULL, "Zy");
      });
      mb.forClasses(classes, gun);
      if (classes === EVERY_CLASS) return;
      const plug = (y: number, off: number): Vec3[] => [z - hw - 0.01, z + hw + 0.01].map((e) => hullAtZ(e, y, off));
      mb.forClasses(EVERY_CLASS & ~classes, () =>
        mb.grid(
          [plug(GUN_LOW - 0.03, 0.04), plug(GUN_Y, 0.02), plug(GUN_HIGH, 0)],
          (r) => shade(vary(C.oakSide, 0.1, 17, k + side), shadeSteps[r] ?? 1),
          MAT.HULL,
          { flip: true, uv: (r, c) => [c * 0.02, (r - 0.25) * 0.2244] },
        ));
    });
  });
}
