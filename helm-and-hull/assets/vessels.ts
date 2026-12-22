// Primary ship hull builder (`ship_hull`): clinker strakes, wales, gunwales,
// planked main/quarter decks, quarterdeck bulkhead, backbone/rudder, and helm.
// Class-masked gunports allow one hull mesh to serve brigantine, sloop, and frigate.

import type { MegaBufMeshInput } from "@hull-lang/engine/core/mesh/codec";
import { createMeshBuilder, MAT, type MatId, type MeshBuilder } from "./geometry.ts";
import {
  C, hash, item, lerp, mul, PAINT_GAMMA, range, shade, vary,
  type Rgb, type Vec2, type Vec3,
} from "./math.ts";
import {
  aftRailY, BREAK_Z, deckY, GUN_HIGH, GUN_LOW, GUN_STATIONS, GUN_Y,
  hullAtU, hullAtZ, PORT, quarterY, sheerY, stemZ,
} from "./hull-lines.ts";
import { archWindow, buildBeakhead, buildGuns, buildStern } from "./vessel-details.ts";

/** Longitudinal planks between two z limits. Each plank has its own tone and dark caulked edges. */
function plankDeck(
  mb: MeshBuilder,
  zs: readonly number[],
  yAt: (z: number) => number,
  halfAt: (z: number) => number,
  planks: number,
  seed: number,
): void {
  for (const k of range(planks)) {
    const tone = vary(C.deck, 0.16, seed, k);
    const edge = (f: number): Vec3[] => zs.map((z) => {
      const w = halfAt(z);
      const s = lerp(-1, 1, f);
      return [s * w, yAt(z) + 0.05 * (1 - s * s), z];
    });
    mb.grid(
      [edge(k / planks), edge((k + 1) / planks)],
      (_r, c) => shade(tone, 0.93 + 0.14 * hash(seed, k, c)),
      MAT.DECK,
      { uv: (r, c) => [c * 0.02, (k + r - 0.25) * 0.2244] },
    );
  }
}

function buildDecks(mb: MeshBuilder): void {
  const mainZ = [BREAK_Z, 0, 2.2, 3.7, 4.7, 5.5, 5.95];
  plankDeck(mb, mainZ, deckY, (z) => Math.max(hullAtZ(z, deckY(z), -0.1)[0], 0.02), 10, 11);
  const quarterZ = [-5.4, -3.8, BREAK_Z];
  plankDeck(mb, quarterZ, quarterY, (z) => hullAtZ(z, quarterY(z), -0.12)[0], 10, 23);

  // Quarterdeck bulkhead: door, lit windows, gilt beam
  const z = BREAK_Z;
  const [y0, y1] = [deckY(z) - 0.02, quarterY(z) + 0.04];
  const w0 = hullAtZ(z, y0, -0.1)[0];
  const w1 = hullAtZ(z, y1, -0.1)[0];
  mb.face([[-w0, y0, z], [w0, y0, z], [w1, y1, z], [-w1, y1, z]], C.oak, MAT.HULL);
  mb.box(0, y1 - 0.02, z + 0.05, w1, 0.05, 0.08, C.gold, MAT.GILT, "xXz");
  mb.box(0, y0 + 0.6, z + 0.03, 0.34, 0.6, 0.04, C.oakBlack, MAT.TAR, "yz");
  mb.face(
    [[-0.27, y0 + 0.05, z + 0.085], [0.27, y0 + 0.05, z + 0.085], [0.27, y0 + 1.13, z + 0.085], [-0.27, y0 + 1.13, z + 0.085]],
    C.oakLight, MAT.HULL,
  );
  mb.bothSides((side) => {
    archWindow(mb, [1.6, y0 + 0.82, z + 0.01], [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 0.2, 0.3, 90 + side);
    // Companion stairs to the quarterdeck
    const steps = 5;
    for (const s of range(steps)) {
      const h = ((y1 - y0) * (steps - s)) / (steps + 1);
      mb.box(0.92, y0 + h / 2, z + 0.12 + s * 0.23, 0.26, h / 2, 0.115, vary(C.oakLight, 0.1, 31, s), MAT.HULL, "yzxX");
    }
    const [low, high] = [(y1 - y0) / (steps + 1), ((y1 - y0) * steps) / (steps + 1)];
    for (const x of [0.66, 1.18]) {
      const sidePts: Vec3[] = [[x, y0, z], [x, y0, z + 1.16], [x, y0 + low + 0.12, z + 1.16], [x, y0 + high + 0.06, z]];
      mb.face(x < 0.9 ? sidePts : [...sidePts].reverse(), C.oakDark, MAT.HULL);
    }
    // Break rail, open at the stairs
    for (const x of [0.2, 0.6, 1.26, 1.7]) {
      mb.tube([[x, y1, z - 0.06], [x, y1 + 0.42, z - 0.06]], 0.034, 4, C.oakLight, MAT.HULL);
    }
    for (const [a, b] of [[0, 0.64], [1.22, 1.9]] as const) {
      mb.tube([[a, y1 + 0.44, z - 0.06], [b, y1 + 0.44, z - 0.06]], 0.055, 4, C.oakDark, MAT.HULL, { caps: true });
    }
  });

  // Breasthook: knee that ties the bulwarks to the stem under the bowsprit
  const by = sheerY(5.5) - 0.02;
  const bx = hullAtZ(5.4, by, -0.12)[0];
  mb.face([[-bx, by, 5.4], [0, by + 0.05, 6.12], [bx, by, 5.4]], C.oakDark, MAT.HULL);

  // Cargo hatch with a grating
  const hy = deckY(0.9) + 0.05;
  mb.box(0, hy + 0.06, 0.75, 0.62, 0.1, 0.72, C.oakDark, MAT.HULL, "yY");
  mb.face([[-0.62, hy + 0.13, 1.47], [0.62, hy + 0.13, 1.47], [0.62, hy + 0.13, 0.03], [-0.62, hy + 0.13, 0.03]], C.ironDark, MAT.DECK);
  for (const i of range(6)) {
    mb.box(-0.55 + i * 0.22, hy + 0.17, 0.75, 0.04, 0.035, 0.72, C.oakLight, MAT.HULL, "yzZxX");
  }
  for (const i of range(7)) {
    const cz = 0.12 + i * 0.21;
    mb.face(
      [[-0.6, hy + 0.18, cz + 0.035], [0.6, hy + 0.18, cz + 0.035], [0.6, hy + 0.18, cz - 0.035], [-0.6, hy + 0.18, cz - 0.035]],
      C.oakSide, MAT.HULL,
    );
  }

  // Capstan abaft the foremast
  mb.at([0, deckY(2.15) + 0.04, 2.15], null, () => {
    mb.tube([[0, 0, 0], [0, 0.4, 0], [0, 0.45, 0], [0, 0.6, 0]], [0.24, 0.13, 0.24, 0.21], 7, C.oak, MAT.HULL, { caps: true });
    mb.tube([[-0.62, 0.51, 0.1], [0.62, 0.51, -0.1]], 0.03, 4, C.oakLight, MAT.HULL, { caps: true });
  });
}

/** Sternpost, keel, and stempost as one hard-edged timber. */
function buildBackbone(mb: MeshBuilder): void {
  const line: Vec2[] = [
    [0.35, -5.02], [-0.5, -4.98], [-1.3, -4.9], [-1.3, -2.5], [-1.3, 0], [-1.3, 2.5], [-1.3, 4.2],
    ...[-1.05, -0.6, 0, 0.9, 2.0, 3.12].map((y): Vec2 => [y, stemZ(y) - 0.03]),
  ];
  const outward: Vec2[] = line.map((_p, i) => {
    const a = item(line, Math.max(i - 1, 0));
    const b = item(line, Math.min(i + 1, line.length - 1));
    const ty = b[0] - a[0];
    const tz = b[1] - a[1];
    const l = Math.hypot(ty, tz);
    return [-tz / l, ty / l]; // tangent runs stern -> keel -> bow, so this points out of the hull
  });
  const row = (x: number, d: number): Vec3[] => line.map(([y, z], i) => {
    const out = item(outward, i);
    return [x, Math.max(y + out[0] * d, -1.5), z + out[1] * d];
  });
  const tone = (_r: number, c: number): Rgb => (item(line, c)[0] < 0.2 ? C.oakBlack : C.oakDark);
  mb.bothSides(() => mb.grid([row(0.1, -0.12), row(0.1, 0.2)], tone, MAT.TAR));
  mb.grid([row(0.1, 0.2), row(-0.1, 0.2)], tone, MAT.TAR);
  const top = line.length - 1;
  const rPosIn = row(0.1, -0.12);
  const rNegIn = row(-0.1, -0.12);
  const rNegOut = row(-0.1, 0.2);
  const rPosOut = row(0.1, 0.2);
  mb.face([item(rPosIn, top), item(rNegIn, top), item(rNegOut, top), item(rPosOut, top)], C.gold, MAT.GILT);
  // Aft face of the stem, visible from the deck
  mb.face([item(rNegIn, top - 1), item(rNegIn, top), item(rPosIn, top), item(rPosIn, top - 1)], C.oakDark, MAT.HULL);
  // Rudder
  mb.box(0, -0.35, -5.3, 0.06, 0.95, 0.2, C.oakDark, MAT.TAR, "Z");
  for (const y of [-0.8, 0.1]) mb.box(0, y, -5.26, 0.085, 0.05, 0.25, C.iron, MAT.IRON, "Z");
}

function buildHelm(mb: MeshBuilder): void {
  const z = -3.35;
  const y = quarterY(z) + 0.04;
  mb.box(0, y + 0.3, z - 0.16, 0.09, 0.32, 0.09, C.oakDark, MAT.HULL, "y");
  mb.at([0, y + 0.62, z], [[1, 0, 0], [0, 0, 1], [0, -1, 0]], () => {
    const R = 0.4;
    mb.tube(range(13).map((i): Vec3 => [Math.cos((i / 12) * Math.PI * 2) * R, 0, Math.sin((i / 12) * Math.PI * 2) * R]), 0.04, 4, C.oakLight, MAT.HULL);
    for (const i of range(8)) {
      const a = ((i + 0.5) / 8) * Math.PI * 2;
      const d: Vec3 = [Math.cos(a), 0, Math.sin(a)];
      mb.tube([mul(d, 0.05), mul(d, 0.56)], [0.024, 0.03], 3, C.oak, MAT.HULL);
    }
    mb.lathe([[-0.1, 0.07], [0.07, 0.09], [0.1, 0]], 6, C.brass, MAT.GILT);
  });
  // Binnacle with a lit compass hood
  mb.box(0, y + 0.22, z + 0.62, 0.17, 0.24, 0.14, C.oak, MAT.HULL, "y");
  mb.face([[0.12, y + 0.26, z + 0.47], [-0.12, y + 0.26, z + 0.47], [-0.12, y + 0.42, z + 0.47], [0.12, y + 0.42, z + 0.47]], C.amberHot, MAT.GLASS);
  mb.at([0, y + 0.46, z + 0.62], null, () => mb.lathe([[0, 0.15], [0.09, 0.13], [0.17, 0.05], [0.24, 0]], 7, C.brass, MAT.GILT));
}

export function buildShipHull(): MegaBufMeshInput {
  const mb = createMeshBuilder("ship_hull", PAINT_GAMMA);
  const M = 12;
  // Stations bunch toward the bow, where the plan curve is tightest.
  const stations = range(M + 1).map((k) => k / M + 0.11 * Math.sin((Math.PI * k) / M));
  const zNom = (u: number): number => lerp(-5.5, 6.05, u);
  const rise = (u: number, w: number): number => 0.01 * zNom(u) ** 2 * w;

  type StrakeDef = readonly [(u: number) => number, (u: number) => number, Rgb, MatId];
  // Clinker strakes: [bottom(u), top(u), colour, material]. Each lower edge laps over the strake
  // below. The gun strake between 1.36 and 1.83 is built separately, because the ports pierce it.
  const strakes: readonly StrakeDef[] = [
    [() => -1.32, (u) => -0.75 + rise(u, 0.4), C.weed, MAT.TAR],
    [(u) => -0.75 + rise(u, 0.4), (u) => -0.2 + rise(u, 0.6), C.weed, MAT.TAR],
    [(u) => -0.2 + rise(u, 0.6), (u) => 0.22 + rise(u, 0.5), C.tar, MAT.TAR],
    [(u) => 0.22 + rise(u, 0.5), (u) => 0.58 + rise(u, 0.3), C.oakDark, MAT.HULL],
    [(u) => 0.58 + rise(u, 0.3), () => 0.895, C.oak, MAT.HULL],
    [() => 0.93, () => 1.15, C.band, MAT.HULL],
    [() => 1.15, () => GUN_LOW, C.oak, MAT.HULL],
    [() => GUN_HIGH, (u) => sheerY(zNom(u)), C.teamDark, MAT.TEAM],
  ];
  const strakeUv = (r: number, c: number): Vec2 => [c * 0.02, (r - 0.25) * 0.2244];
  const gunShadeSteps = [1.1, 0.96, 0.78] as const;

  mb.bothSides(() => {
    strakes.forEach(([lo, hi, col, mat], s) => {
      const lap = s === 0 || s === 5 || s === 7 ? 0 : 0.03;
      const bottom = stations.map((u) => hullAtU(u, lo(u) - lap, 0.045));
      const top = stations.map((u) => hullAtU(u, hi(u)));
      const [foot, head] = mat === MAT.TEAM ? [1, 0.88] : [1.12, 0.74];
      const tone = (r: number, c: number): Rgb =>
        shade(vary(col, 0.1, s, c >> 2), (r === 0 ? foot : head) * (0.95 + 0.1 * hash(s, c, 7)));
      mb.grid([bottom, top], tone, mat, { flip: true, uv: strakeUv });
      if (s === 6) {
        const under = stations.map((u) => hullAtU(u, lo(u) - lap, -0.01));
        mb.grid([under, bottom], shade(col, 0.42), MAT.HULL, { flip: true, uv: strakeUv });
      }
    });

    // Half-round wales frame the painted gun strake
    const wale = (y: number, h: number, off: number, col: Rgb, mat: MatId): void => {
      const row = (dy: number, o: number): Vec3[] => stations.map((u) => hullAtU(u, y + dy, o));
      mb.grid([row(-h, 0.01), row(0, off), row(h, 0.01)], col, mat, { flip: true });
    };
    wale(0.905, 0.075, 0.1, C.oakBlack, MAT.TAR);
    wale(GUN_HIGH, 0.045, 0.085, C.gold, MAT.GILT);

    // Gun strake: solid planking between the ports
    const edges = [-5.5, ...GUN_STATIONS.flatMap(({ z }) => [z - PORT.hw, z + PORT.hw]), 6.0];
    for (let i = 0; i < edges.length; i += 2) {
      const steps = i === edges.length - 2 ? 6 : i === 0 ? 4 : 1;
      const e0 = item(edges, i);
      const e1 = item(edges, i + 1);
      const zs = range(steps + 1).map((k) => lerp(e0, e1, k / steps));
      const course = (y: number, off: number): Vec3[] => zs.map((z) => hullAtZ(z, y, off));
      const tone = (r: number, c: number): Rgb =>
        shade(vary(C.oakSide, 0.1, 17, i), (gunShadeSteps[r] ?? 1) * (0.95 + 0.1 * hash(i, c, 19)));
      mb.grid([course(GUN_LOW - 0.03, 0.04), course(GUN_Y, 0.02), course(GUN_HIGH, 0)], tone, MAT.HULL, { flip: true, uv: strakeUv });
    }

    // Gunwale cap along the sheer
    const capRow = (dy: number, off: number): Vec3[] => stations.map((u) => {
      const p = hullAtU(u, sheerY(zNom(u)) + dy, off);
      return [Math.max(p[0], 0.01), p[1], p[2]];
    });
    const [outLow, outHigh, inHigh] = [capRow(-0.07, 0.085), capRow(0.05, 0.085), capRow(0.05, -0.15)];
    mb.grid([outLow, outHigh], C.oakBlack, MAT.TAR, { flip: true });
    mb.grid([outHigh, inHigh], C.oakDark, MAT.HULL, { flip: true });

    // Inner face of the waist bulwark
    const waistZ = [BREAK_Z - 0.05, -0.6, 1.0, 2.5, 3.7, 4.6, 5.3, 5.75, 5.95];
    const inner = (yf: (z: number) => number): Vec3[] => waistZ.map((z) => {
      const p = hullAtZ(z, yf(z), -0.15);
      return [Math.max(p[0], 0.02), p[1], p[2]];
    });
    mb.grid([inner((z) => deckY(z) - 0.02), inner((z) => sheerY(z) + 0.05)], (r) => shade(C.oak, r === 0 ? 0.55 : 0.95), MAT.HULL);

    // Raised quarterdeck side: painted panel, gilt cap, inner lining
    const aftZ = range(5).map((i) => lerp(-5.46, BREAK_Z, i / 4));
    const aft = (yf: (z: number) => number, off: number): Vec3[] => aftZ.map((z) => hullAtZ(z, yf(z), off));
    const aftLow = aft((z) => sheerY(z) + 0.02, 0.03);
    const aftHigh = aft(aftRailY, 0.0);
    const inHi = aft((z) => aftRailY(z) + 0.05, -0.18);
    const inLo = aft((z) => quarterY(z) - 0.02, -0.17);
    mb.grid([aftLow, aftHigh], (r, c) => shade(C.paint, 0.9 + 0.3 * hash(r, c, 3)), MAT.TAR, { flip: true });
    mb.grid([inLo, inHi], shade(C.oak, 0.8), MAT.HULL);
    const capA = aft((z) => aftRailY(z) - 0.03, 0.06);
    const capB = aft((z) => aftRailY(z) + 0.05, 0.06);
    const capC = aft((z) => aftRailY(z) + 0.05, -0.18);
    mb.grid([capA, capB], C.gold, MAT.GILT, { flip: true });
    mb.grid([capB, capC], C.goldDark, MAT.GILT, { flip: true });
    mb.face([item(inLo, 4), item(aftLow, 4), item(aftHigh, 4), item(inHi, 4)], C.gold, MAT.GILT);

    // Quarterdeck balustrade
    const railTop = (z: number): number => aftRailY(z) + 0.4;
    for (const i of range(6)) {
      const z = lerp(-5.2, BREAK_Z - 0.08, i / 5);
      const foot = hullAtZ(z, aftRailY(z), -0.06);
      mb.tube([[foot[0], foot[1] + 0.03, z], [foot[0], foot[1] + 0.2, z], [foot[0], foot[1] + 0.4, z]], [0.03, 0.055, 0.028], 4, C.oakLight, MAT.HULL);
    }
    mb.tube(aftZ.map((z): Vec3 => [hullAtZ(z, aftRailY(z), -0.06)[0], railTop(z) + 0.02, z]), 0.065, 4, C.oakDark, MAT.HULL, { caps: true });

    // Waist stanchions and rail
    for (const z of [-1.0, 0.15, 1.3, 3.4, 4.6]) {
      const p = hullAtZ(z, sheerY(z), -0.04);
      mb.tube([[p[0], p[1] + 0.03, p[2]], [p[0], p[1] + 0.33, p[2]]], 0.034, 4, C.oakDark, MAT.HULL);
    }
    mb.tube([-2.15, -1.2, 0, 1.2, 2.4, 3.6, 4.6, 5.3].map((z): Vec3 => {
      const p = hullAtZ(z, sheerY(z), -0.04);
      return [p[0], p[1] + 0.35, p[2]];
    }), 0.045, 4, C.oakLight, MAT.HULL, { caps: true });
  });

  buildDecks(mb);
  buildBackbone(mb);
  buildStern(mb);
  buildBeakhead(mb);
  buildGuns(mb);
  buildHelm(mb);

  // Channels spread the shrouds clear of the rail
  mb.bothSides(() => {
    for (const z of [2.25, -2.0]) {
      const p = hullAtZ(z, 2.16, 0.12);
      mb.box(p[0], p[1], z, 0.13, 0.035, 0.72, C.oakBlack, MAT.TAR, "x");
    }
  });
  return mb.build();
}
