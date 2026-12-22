// Masts, yards, fighting tops, standing rigging, pennants (`ship_mast`),
// plus square sails, triangular jib, bolt ropes, and sheets (`ship_sail`).

import type { MegaBufMeshInput } from "@hull-lang/engine/core/mesh/codec";
import { createMeshBuilder, MAT, type LatheProfilePoint } from "./geometry.ts";
import {
  add, basisAlongY, C, clamp, hash, item, lerp, lerp3, PAINT_GAMMA, range, shade, sub, vary,
  type Rgb, type Vec2, type Vec3,
} from "./math.ts";
import {
  bowspritY, foreMastZ, hullAtZ, JIB_ANCHOR_MIN_Z, mainMastZ, STAY, stemZ, YARDS,
  type YardSpec,
} from "./hull-lines.ts";

export function buildShipMast(): MegaBufMeshInput {
  const mb = createMeshBuilder("ship_mast", PAINT_GAMMA);
  const spar: Rgb = [138, 92, 52];
  interface MastSpec {
    readonly zAt: (y: number) => number;
    readonly top: number;
    readonly platform: number;
    readonly yards: readonly [YardSpec, YardSpec];
    readonly shroudZ: number;
  }
  const masts: readonly MastSpec[] = [
    { zAt: foreMastZ, top: 10.9, platform: 6.85, yards: [YARDS.foreCourse, YARDS.foreTop], shroudZ: 2.25 },
    { zAt: mainMastZ, top: 11.9, platform: 7.45, yards: [YARDS.mainCourse, YARDS.mainTop], shroudZ: -2.0 },
  ];
  const rope = (a: Vec3, b: Vec3, sag: number, r = 0.028, steps = 3): void =>
    mb.tube(range(steps).map((i): Vec3 => {
      const t = i / (steps - 1);
      const p = lerp3(a, b, t);
      return [p[0], p[1] - Math.sin(t * Math.PI) * sag, p[2]];
    }), r, 3, C.ropeTar, MAT.DECK);

  masts.forEach((m, mi) => {
    const P = (y: number, dx = 0, dz = 0): Vec3 => [dx, y, m.zAt(y) + dz];
    const axis = basisAlongY(sub(P(10), P(2)), [1, 0, 0]);
    // Lower mast, topmast, hoops, cap, gilt truck
    mb.tube([1.1, 3.5, 5.5, m.platform + 0.75].map((y) => P(y)), [0.25, 0.235, 0.21, 0.17], 8, (j) => vary(spar, 0.08, mi, j), MAT.HULL, { caps: true });
    mb.tube([m.platform + 0.1, 9, m.top - 0.1].map((y) => P(y, 0, 0.27 * clamp((m.top - y) / 3, 0, 1))), [0.13, 0.11, 0.055], 7, shade(spar, 1.1), MAT.HULL);
    mb.at(P(4.2), axis, () => mb.lathe([[-0.07, 0.255], [0.07, 0.253]], 8, C.iron, MAT.IRON));
    mb.at(P(m.platform + 0.72, 0, 0.13), axis, () => mb.box(0, 0, 0, 0.17, 0.06, 0.32, C.oakBlack, MAT.TAR));
    mb.at(P(m.top - 0.14), null, () => mb.lathe([[0, 0.05], [0.1, 0.13], [0.24, 0]], 7, C.gold, MAT.GILT));

    // Fighting top: flared bowl, floor, railing
    mb.at(P(m.platform), null, () => {
      const wall: readonly LatheProfilePoint[] = [
        [-0.34, 0.24, C.oakBlack], [-0.04, 0.66, C.oakDark], [0.06, 0.7, C.gold], [0.06, 0.1, C.deck],
      ];
      mb.lathe(wall, 8, C.oakDark, MAT.HULL);
      for (const i of range(8)) {
        const a = (i / 8) * Math.PI * 2;
        const d: Vec3 = [Math.cos(a) * 0.65, 0, Math.sin(a) * 0.65];
        mb.tube([[d[0], 0.07, d[2]], [d[0] * 1.05, 0.44, d[2] * 1.05]], 0.026, 3, C.oakLight, MAT.HULL);
      }
      mb.tube(range(9).map((i): Vec3 => [Math.cos((i / 8) * Math.PI * 2) * 0.68, 0.45, Math.sin((i / 8) * Math.PI * 2) * 0.68]), 0.04, 4, C.oakDark, MAT.HULL);
    });

    // Yards hang forward of the mast, with lifts and braces
    for (const { y, half, r, z: zc } of m.yards) {
      mb.tube([-1, -0.62, 0, 0.62, 1].map((s): Vec3 => [s * half, y, zc]), [0.045, r * 0.85, r, r * 0.85, 0.045], 6, (j) => vary(spar, 0.1, mi, j, 5), MAT.HULL, { caps: true });
      mb.box(0, y, zc - 0.14, 0.13, 0.1, 0.14, C.iron, MAT.IRON, "zZ");
      mb.bothSides(() => {
        const tip: Vec3 = [half * 0.94, y + 0.05, zc];
        const above = y > m.platform ? Math.min(y + 1.0, m.top - 0.25) : m.platform + 0.75;
        rope(P(above, 0.06), tip, 0.06, 0.022);
        // Braces run aft and outboard of the next mast's canvas: waist rail, then quarterdeck rail
        const lead: Vec3 = mi === 0 ? [2.12, 2.6, -0.5] : [1.45, 3.62, -5.2];
        rope([half * 0.94, y - 0.04, zc], lead, 0.25, 0.02);
      });
    }

    // Shrouds with ratlines, plus a backstay from the topmast head
    mb.bothSides(() => {
      const channel = (dz: number): Vec3 => {
        const z = m.shroudZ + dz;
        return [hullAtZ(m.shroudZ, 2.16, 0.12)[0] + 0.1, 2.2, z];
      };
      const spread = [0.58, 0.18, -0.22, -0.62];
      const heads = spread.map((s) => P(m.platform - 0.12, 0.34, s * 0.35));
      const feet = spread.map(channel);
      spread.forEach((_, i) => {
        const foot = item(feet, i);
        mb.tube([foot, item(heads, i)], 0.034, 3, C.ropeTar, MAT.DECK);
        mb.tube([0.02, 0.12, 0.22].map((h) => add(foot, [-0.03 * h, h, 0])), [0.03, 0.095, 0.03], 3, C.oakBlack, MAT.TAR);
      });
      for (const i of range(6)) {
        const t = 0.14 + i * 0.135;
        mb.tube([lerp3(item(feet, 0), item(heads, 0), t), lerp3(item(feet, 3), item(heads, 3), t)], 0.018, 3, C.rope, MAT.DECK);
      }
      rope(P(m.top - 0.5, 0.05), channel(-0.72), 0, 0.024, 2);
      // Topmast shrouds
      for (const s of [0.25, -0.25]) rope(P(m.platform + 0.08, 0.66, s), P(m.yards[1].y - 0.25, 0.08), 0, 0.022, 2);
    });
  });

  // Fore-and-aft stays
  const sprit = (z: number): Vec3 => [0, bowspritY(z) + 0.1, z];
  rope(STAY[0], STAY[1], 0, 0.03, 2);
  rope([0, 7.5, foreMastZ(7.5) + 0.1], sprit(8.0), 0.05, 0.034);
  rope([0, 11.4, mainMastZ(11.4)], [0, 7.65, foreMastZ(7.65) - 0.1], 0.12, 0.028);
  rope([0, 7.35, mainMastZ(7.35) + 0.7], [0, 6.62, foreMastZ(6.62) - 0.3], 0.1, 0.032);
  // Bobstay and bowsprit shrouds
  rope([0, bowspritY(9.6) - 0.12, 9.6], [0, 1.3, stemZ(1.3) + 0.14], 0.12, 0.03);
  mb.bothSides(() => rope([0.1, bowspritY(9.6), 9.6], hullAtZ(4.95, 2.3, 0.06), 0.1, 0.024));

  // Swallowtail pennants. The wind that fills the sails also carries them forward and to leeward.
  // uv.x runs 0 at the hoist to 1 at the fly, so ships.wgsl can ripple the free end only.
  const pennant = (y: number, z: number, len: number, h: number): void => {
    const N = 10;
    const point = (t: number, side: number): Vec3 => {
      const wave = Math.sin(t * 7.5) * 0.16 * t * len * 0.4;
      const half = lerp(h, h * 0.3, t) * (t === 1 ? 1.6 : 1);
      return [t * len * 0.42 + wave, y - t * t * 0.28 + side * half + Math.sin(t * 5) * 0.05, z + t * len * 0.9 - wave * 0.4];
    };
    const ts = range(N + 1).map((i) => i / N);
    const mid = ts.map((t) => (t === 1 ? point(0.94, 0) : point(t, 0)));
    const tone = (a: Rgb, b: Rgb) => (r: number, c: number): Rgb => shade(r === 0 ? a : b, 0.9 + 0.1 * Math.sin(c * 1.6));
    const uv = (v0: number) => (r: number, c: number): Vec2 => [c / N, v0 + r * 0.5];
    mb.grid([ts.map((t) => point(t, -1)), mid], tone(C.teamDark, C.teamLight), MAT.TEAM, { uv: uv(0) });
    mb.grid([mid, ts.map((t) => point(t, 1))], tone(C.teamLight, C.teamDark), MAT.TEAM, { uv: uv(0.5) });
  };
  pennant(11.45, mainMastZ(11.45) + 0.05, 3.1, 0.24);
  pennant(10.45, foreMastZ(10.45) + 0.05, 2.0, 0.17);
  return mb.build();
}

interface SquareSailSpec {
  readonly foot: number;
  readonly headHalf: number;
  readonly footHalf: number;
  readonly zFoot: number;
  readonly belly: number;
  readonly roach: number;
  readonly sheetTo: Vec3;
}

export function buildShipSail(): MegaBufMeshInput {
  const mb = createMeshBuilder("ship_sail", PAINT_GAMMA);
  const steps = (n: number): number[] => range(n + 1).map((i) => i / n);

  /**
   * surface(u, v) -> point; anchorAt(v) -> [anchorY, anchorZ]. `loose` lists the free edges that
   * carry a bolt rope. Rope is MAT.DECK, so team dye and torn-canvas holes skip it.
   * ships.wgsl draws hems, stitching, and reef points from the normalized UV.
   */
  const cloth = (
    surface: (u: number, v: number) => Vec3,
    anchorAt: (v: number) => Vec2,
    us: readonly number[],
    vs: readonly number[],
    loose: readonly (readonly Vec2[])[],
  ): void => {
    const tone = (r: number, c: number): Rgb => {
      const [u, v] = [item(us, c), item(vs, r)];
      const seam = c % 2 === 0 ? 0.88 : 1;
      // Creases fan out from the clews, where the sheets pull
      const crease = [u, 1 - u].reduce(
        (f, du) => f - 0.2 * Math.exp(-3.2 * Math.hypot(du, v)) * (0.5 + 0.5 * Math.sin(Math.atan2(v, du) * 13)),
        1,
      );
      const patch = Math.min(Math.hypot(u, v), Math.hypot(1 - u, v)) < 0.22 ? 0.86 : 1;
      return shade(lerp3(C.canvasShade, C.canvas, clamp(v * 1.4 + 0.15, 0, 1)), seam * crease * patch * (0.95 + 0.08 * hash(r, c, 13)));
    };
    mb.grid(vs.map((v) => us.map((u) => surface(u, v))), tone, MAT.CLOTH, {
      uv: (r, c) => [item(us, c), item(vs, r)],
      anchor: (r) => anchorAt(item(vs, r)),
    });
    for (const run of loose) {
      mb.tube(run.map(([u, v]) => surface(u, v)), 0.034, 3, C.rope, MAT.DECK, {
        uvs: run,
        anchors: run.map(([, v]) => anchorAt(v)),
      });
    }
  };

  /** Rope from a clew to a fixed point. The clew end moves with the cloth; the other end is its own anchor. */
  const sheet = (surface: (u: number, v: number) => Vec3, anchorAt: (v: number) => Vec2, u: number, to: Vec3): void =>
    mb.tube([surface(u, 0), to], 0.028, 3, C.ropeTar, MAT.DECK, {
      uvs: [[u, 0], [0, 1]],
      anchors: [anchorAt(0), [to[1], to[2]]],
    });

  const squareSail = (spar: YardSpec, spec: SquareSailSpec): void => {
    const PANELS = 5;
    const anchor: Vec2 = [spar.y - spar.r * 0.9, spar.z + 0.04];
    if (anchor[1] >= JIB_ANCHOR_MIN_Z) throw new Error("square sail anchor reads as a jib in ships.wgsl");
    const anchorAt = (): Vec2 => anchor;
    const surface = (u: number, v: number): Vec3 => {
      const s = 2 * u - 1;
      const across = 1 - Math.abs(s) ** 2.3;
      const x = s * (lerp(spec.footHalf, spec.headHalf, v) - 0.13 * Math.sin(Math.PI * v));
      const y = spec.foot + v * (anchor[0] - spec.foot) + spec.roach * (1 - v) ** 2 * (1 - s * s);
      // Fullest a third of the way up. The foot is loose, so it keeps some draft.
      const draft = Math.sin(Math.PI * (0.2 + 0.8 * v));
      const seams = 0.05 * Math.abs(Math.sin(Math.PI * u * PANELS)) * Math.sin(Math.PI * v);
      return [x, y, lerp(spec.zFoot, anchor[1], v) + spec.belly * across * draft + seams];
    };
    cloth(surface, anchorAt, steps(PANELS * 2), steps(7), [
      range(5).map((i): Vec2 => [0, 1 - i / 4]),
      range(8).map((i): Vec2 => [i / 7, 0]),
      range(5).map((i): Vec2 => [1, i / 4]),
    ]);
    sheet(surface, anchorAt, 1, spec.sheetTo);
    sheet(surface, anchorAt, 0, [-spec.sheetTo[0], spec.sheetTo[1], spec.sheetTo[2]]);
  };
  const yardarm = (spar: YardSpec): Vec3 => [spar.half * 0.92, spar.y + spar.r, spar.z];
  squareSail(YARDS.foreCourse, { foot: 3.5, headHalf: 3.0, footHalf: 3.2, zFoot: 3.42, belly: 1.05, roach: 0.45, sheetTo: [2.12, 2.56, 0.1] });
  squareSail(YARDS.foreTop, { foot: 6.62, headHalf: 2.1, footHalf: 2.95, zFoot: 3.3, belly: 0.85, roach: 0.5, sheetTo: yardarm(YARDS.foreCourse) });
  squareSail(YARDS.mainCourse, { foot: 3.75, headHalf: 3.4, footHalf: 3.55, zFoot: -0.98, belly: 1.1, roach: 0.4, sheetTo: [1.55, 3.55, -4.3] });
  squareSail(YARDS.mainTop, { foot: 7.18, headHalf: 2.35, footHalf: 3.3, zFoot: -1.18, belly: 0.95, roach: 0.55, sheetTo: yardarm(YARDS.mainCourse) });

  // Jib: u=0 lies exactly on the stay, v runs tack -> head, and the draft falls to leeward
  const luff = (v: number): Vec3 => lerp3(STAY[0], STAY[1], lerp(0.95, 0.22, v));
  const clew: Vec3 = [0.35, 3.9, 5.3];
  const peak = lerp3(luff(1), clew, 0.03);
  const jib = (u: number, v: number): Vec3 => {
    const p = lerp3(luff(v), lerp3(clew, peak, v), u);
    const draft = Math.sin(Math.PI * (1 - u) ** 0.8) * Math.sin(Math.PI * (0.12 + 0.88 * v));
    return [p[0] + 0.62 * draft, p[1] - 0.22 * Math.sin(Math.PI * u) * (1 - v) ** 2, p[2] - 0.18 * Math.sin(Math.PI * v) * u];
  };
  const jibAnchor = (v: number): Vec2 => {
    const p = luff(v);
    return [p[1], p[2]];
  };
  if (jibAnchor(1)[1] <= JIB_ANCHOR_MIN_Z) throw new Error("jib anchor reads as a square sail in ships.wgsl");
  cloth(jib, jibAnchor, steps(6), steps(8), [
    range(6).map((i): Vec2 => [1, 1 - i / 5]),
    range(6).map((i): Vec2 => [1 - i / 5, 0]),
  ]);
  sheet(jib, jibAnchor, 1, [1.35, 2.75, 4.0]);
  return mb.build();
}
