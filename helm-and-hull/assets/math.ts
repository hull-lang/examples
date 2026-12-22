// Vector math, deterministic hash noise, color palette, and RGBA8 float-safe packing
// for HELM & HULL procedural geometry (Y-up right-handed, +Z bow, +X starboard).

export type Vec2 = readonly [number, number];
export type Vec3 = readonly [number, number, number];
export type Rgb = readonly [number, number, number];
export type Basis = readonly [Vec3, Vec3, Vec3];

// The shader treats vertex colour as linear light. The palette below is authored by eye on a
// display, so the baker applies this curve. 1.7 (not 2.2) keeps hulls readable in storm light.
export const PAINT_GAMMA = 1.7;

export const C = {
  oak: [120, 70, 35], oakLight: [158, 102, 54], oakDark: [66, 38, 22], oakBlack: [36, 24, 18],
  band: [104, 64, 34], oakSide: [138, 86, 46], tar: [40, 31, 26], weed: [44, 58, 42],
  deck: [176, 126, 74], deckDark: [128, 86, 48], paint: [26, 46, 56],
  gold: [204, 138, 50], goldDark: [140, 88, 32], brass: [188, 126, 54],
  iron: [40, 43, 50], ironLight: [74, 78, 88], ironDark: [16, 17, 20],
  amber: [255, 146, 38], amberHot: [255, 206, 92],
  rope: [148, 116, 72], ropeTar: [46, 36, 28],
  canvas: [234, 222, 194], canvasShade: [196, 178, 144],
  basalt: [70, 74, 80], basaltDark: [50, 55, 63], basaltLight: [86, 88, 90], basaltWet: [36, 43, 49],
  tuff: [82, 68, 58], kelp: [50, 62, 36], moss: [72, 86, 42], salt: [150, 149, 140],
  teamDark: [168, 164, 156], teamLight: [226, 222, 214], // neutral: ships.wgsl supplies the hue
} as const satisfies Record<string, Rgb>;

/**
 * Pack RGBA8 (0..255) into a u32 whose bits are always a finite float32. Blue bit 7 and the low
 * seven alpha bits form the exponent, so alpha 255 and 127 both turn blue >= 128 into NaN or Inf,
 * and JS engines may rewrite NaN payloads. Drop one alpha step in those two cases.
 */
export function packRgba8(r: number, g: number, b: number, a = 254): number {
  const alpha = (a & 127) === 127 ? (a & 255) - 1 : a & 255;
  return ((alpha << 24) | ((b & 255) << 16) | ((g & 255) << 8) | (r & 255)) >>> 0;
}

/** Same bits as packRgba8, read as a float32 for vec4.z storage pulling. */
export function packRgba8AsF32(r: number, g: number, b: number, a = 254): number {
  return new Float32Array(new Uint32Array([packRgba8(r, g, b, a)]).buffer)[0] ?? 0;
}

/** Convert CAD Z-up right-handed point/normal (x, y, z) -> Engine Y-up RH (x, z, -y). */
export function convertZUpToYUp(x: number, y: number, z: number): Vec3 {
  return [x, z, -y];
}

export function normalize3(x: number, y: number, z: number): Vec3 {
  const len = Math.hypot(x, y, z);
  if (len < 1e-8) return [0, 1, 0];
  return [x / len, y / len, z / len];
}

export function triPlanarUv(
  x: number,
  y: number,
  z: number,
  nx: number,
  ny: number,
  nz: number,
  scale = 0.25,
): Vec2 {
  const ax = Math.abs(nx);
  const ay = Math.abs(ny);
  const az = Math.abs(nz);
  if (ay >= ax && ay >= az) return [x * scale, z * scale];
  if (ax >= az) return [z * scale, y * scale];
  return [x * scale, y * scale];
}

export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const mul = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
export const hypot3 = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
export const unit = (a: Vec3): Vec3 => normalize3(a[0], a[1], a[2]);
export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
export const lerp3 = (a: Vec3, b: Vec3, t: number): Vec3 => [
  lerp(a[0], b[0], t),
  lerp(a[1], b[1], t),
  lerp(a[2], b[2], t),
];
export const clamp = (x: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, x));
export const range = (n: number): number[] => Array.from({ length: n }, (_, i) => i);

export function item<T>(arr: readonly T[], i: number): T {
  const v = arr[i];
  if (v === undefined) throw new RangeError(`Index ${i} out of bounds (len=${arr.length})`);
  return v;
}

/** Deterministic hash noise in [0, 1). Same input gives the same bake. */
export function hash(a: number, b = 0, c = 0): number {
  let h = Math.imul(a | 0, 374761393) ^ Math.imul(b | 0, 668265263) ^ Math.imul(c | 0, 2147483629) ^ 0x5bd1e995;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = Math.imul(h ^ (h >>> 15), 2246822519);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

export const shade = (c: Rgb, f: number): Rgb => [c[0] * f, c[1] * f, c[2] * f];

/** Per-piece tone variation, so adjacent planks read as separate boards. */
export const vary = (c: Rgb, amount: number, a: number, b = 0, d = 0): Rgb =>
  shade(c, 1 + (hash(a, b, d) - 0.5) * 2 * amount);

/** Area-weighted normal; stable for slightly non-planar polygons. */
export function polygonNormal(pts: readonly Vec3[]): Vec3 {
  let n: Vec3 = [0, 0, 0];
  const p0 = item(pts, 0);
  for (let i = 1; i < pts.length - 1; i++) {
    n = add(n, cross(sub(item(pts, i), p0), sub(item(pts, i + 1), p0)));
  }
  return n;
}

/** Right-handed basis with local +Y along `dir`. */
export function basisAlongY(dir: Vec3, hint: Vec3 = [0, 0, 1]): Basis {
  const y = unit(dir);
  const h: Vec3 = Math.abs(dot(y, hint)) > 0.95 ? [1, 0, 0] : hint;
  const x = unit(cross(y, h));
  return [x, y, cross(x, y)];
}
