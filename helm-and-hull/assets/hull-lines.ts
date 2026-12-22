// Shared naval hull lines, class gun stations, and spar coordinates.
// Read by both vessels and rigging so masts, shrouds, and canvas land exactly on the hull.

import { add, clamp, cross, lerp, mul, sub, unit, type Vec3 } from "./math.ts";

export const BREAK_Z = -2.2; // forward edge of the raised quarterdeck

/**
 * Broadside stations per side: hull z and the ship classes that mount a gun there.
 * sim.hull fire_broadside() spreads 4 (brigantine), 3 (sloop), or 5 (frigate) shots over
 * +-0.575 * half_len. Divided by class_scale in ships.wgsl, those land on these z values within
 * 8 cm. At a station that a class does not use, the port is planked over.
 */
export const CLASS = { BRIGANTINE: 1, SLOOP: 2, FRIGATE: 4 } as const;
export const EVERY_CLASS = CLASS.BRIGANTINE | CLASS.SLOOP | CLASS.FRIGATE;

export interface GunStation {
  readonly z: number;
  readonly classes: number;
}

export const GUN_STATIONS: readonly GunStation[] = [
  { z: -3.08, classes: EVERY_CLASS },
  { z: -1.564, classes: CLASS.FRIGATE },
  { z: -1.035, classes: CLASS.BRIGANTINE },
  { z: 0, classes: CLASS.SLOOP | CLASS.FRIGATE },
  { z: 1.035, classes: CLASS.BRIGANTINE },
  { z: 1.564, classes: CLASS.FRIGATE },
  { z: 3.08, classes: EVERY_CLASS },
];

export const GUN_Y = 1.58; // sim muzzle height: ship origin + 1.55
export const PORT = { hw: 0.2, hh: 0.19 } as const;
export const GUN_LOW = GUN_Y - PORT.hh;
export const GUN_HIGH = GUN_Y + PORT.hh + 0.05;

export const sheerY = (z: number): number => 2.2 + (z < 0.5 ? 0.018 : 0.027) * (z - 0.5) ** 2;
export const deckY = (z: number): number => 1.2 + 0.012 * (z - 0.5) ** 2; // gun carriages stand here
export const quarterY = (z: number): number => 2.72 + 0.02 * (BREAK_Z - z);
export const aftRailY = (z: number): number => 2.98 + 0.075 * (BREAK_Z - z);

export function sternZ(y: number): number {
  if (y < 0.4) return lerp(-4.85, -5.05, clamp((y + 1.3) / 1.7, 0, 1));
  if (y < 1.2) return lerp(-5.05, -5.35, (y - 0.4) / 0.8);
  return -5.35 - 0.075 * Math.min(y - 1.2, 2);
}

export const stemZ = (y: number): number => 4.3 + 1.85 * clamp((y + 1.3) / 4.1, 0, 1.1) ** 0.55;

/** Hull half-breadth at station u (0 = transom, 1 = stem) and height y. */
export function halfBreadth(u: number, y: number): number {
  const z = lerp(-5.5, 6.05, u);
  const aft = clamp((0.2 - z) / 5.7, 0, 1);
  const fwd = clamp((z - 0.2) / 5.85, 0, 1);
  const beam = z < 0.2 ? 2.36 - 0.7 * aft ** 2.2 : 2.36 * (1 - fwd ** 2.7) ** 0.72;
  if (y < 0.55) {
    const h = clamp((y + 1.32) / 1.87, 0, 1);
    const round = (1 - (1 - h) ** 2.3) ** 0.6;
    const vee = h ** 1.3;
    return Math.max(0.09, beam * lerp(round, vee, Math.max(fwd ** 1.6, 0.85 * aft ** 1.8)));
  }
  const g = (y - 0.55) / (sheerY(z) - 0.55);
  const tumblehome = 0.15 + 0.07 * aft - 0.2 * fwd ** 2;
  const flare = 0.2 * fwd ** 3 * (1 - fwd ** 8) * g;
  return Math.max(0.09, beam * (1 - tumblehome * g ** 1.3) + flare);
}

export const hullPoint = (u: number, y: number): Vec3 => [halfBreadth(u, y), y, lerp(sternZ(y), stemZ(y), u)];

/** Starboard hull point at station u, moved `off` metres outward along the surface normal. */
export function hullAtU(u: number, y: number, off = 0): Vec3 {
  const p = hullPoint(u, y);
  if (off === 0) return p;
  const e = 0.012;
  const du = sub(hullPoint(Math.min(u + e, 1), y), hullPoint(Math.max(u - e, 0), y));
  const dy = sub(hullPoint(u, y + e), hullPoint(u, y - e));
  const n = unit(cross(dy, du));
  return add(p, mul(n, off));
}

export const uAtZ = (z: number, y: number): number => clamp((z - sternZ(y)) / (stemZ(y) - sternZ(y)), 0, 1);
export const hullAtZ = (z: number, y: number, off = 0): Vec3 => hullAtU(uAtZ(z, y), y, off);

export const foreMastZ = (y: number): number => 3.05 - 0.035 * (y - 1.2);
export const mainMastZ = (y: number): number => -1.35 - 0.06 * (y - 1.2);

/** Bowsprit axis: heel at z=4.9, tip at z=10.5. */
export const bowspritY = (z: number): number => 2.8 + 0.3 * (z - 4.9);

export interface YardSpec {
  readonly y: number;
  readonly half: number;
  readonly r: number;
  readonly z: number;
}

const yard = (mastZ: (y: number) => number, y: number, half: number, r: number): YardSpec => ({
  y,
  half,
  r,
  z: mastZ(y) + 0.24 + r,
});

/** ship_mast builds the spars from this table; ship_sail hangs the canvas from it. */
export const YARDS = {
  foreCourse: yard(foreMastZ, 6.42, 3.35, 0.125),
  foreTop: yard(foreMastZ, 9.27, 2.4, 0.1),
  mainCourse: yard(mainMastZ, 6.97, 3.75, 0.125),
  mainTop: yard(mainMastZ, 10.27, 2.65, 0.1),
} as const satisfies Record<string, YardSpec>;

/** Straight fore stay: t=0 at the topmast head, t=1 at the bowsprit. The jib luff lies on it. */
export const STAY: readonly [Vec3, Vec3] = [
  [0, 10.4, foreMastZ(10.4) + 0.06],
  [0, bowspritY(10.2) + 0.08, 10.2],
];

// ships.wgsl: anchorZ above this is the jib, below it a square sail
export const JIB_ANCHOR_MIN_Z = 4;
