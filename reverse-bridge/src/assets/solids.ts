import { defineAsset } from "@hull-lang/engine/core/assets/catalog";

type Point = readonly [number, number, number];
type Ring = readonly Point[];

// Small flat-shaded meshes for the repeating kit. Models and primitives
// share the engine's vec4 vertex format and local indices.
class Solid {
  readonly positions: number[] = [];
  readonly normals: number[] = [];
  readonly colors: number[] = [];

  face(a: Point, b: Point, c: Point, color = 0xffffff) {
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const length = Math.hypot(nx, ny, nz);
    if (length < 1e-8) return;
    for (const p of [a, b, c]) {
      this.positions.push(...p, 1);
      this.normals.push(nx / length, ny / length, nz / length, 0);
      this.colors.push(color);
    }
  }

  connect(lo: Ring, hi: Ring, color = 0xffffff, shade = color) {
    for (let i = 0; i < lo.length; i++) {
      const j = (i + 1) % lo.length;
      const a = lo[i], b = lo[j], c = hi[i], d = hi[j];
      if (!a || !b || !c || !d) throw Error("Incomplete loft");
      this.face(a, c, b, color);
      this.face(b, c, d, shade);
    }
  }

  cap(points: Ring, middle: Point, top: boolean, color = 0xffffff) {
    points.forEach((p, i) => {
      const q = points[(i + 1) % points.length];
      if (q) this.face(middle, top ? q : p, top ? p : q, color);
    });
  }

  slab(x: number, y: number, z: number, w: number, h: number, d: number, color = 0xffffff) {
    const ring = (v: number): Point[] => [
      [x - w / 2, v, z - d / 2], [x + w / 2, v, z - d / 2],
      [x + w / 2, v, z + d / 2], [x - w / 2, v, z + d / 2],
    ];
    const a = ring(y - h / 2), b = ring(y + h / 2);
    this.connect(a, b, color);
    this.cap(a, [x, y - h / 2, z], false, color);
    this.cap(b, [x, y + h / 2, z], true, color);
  }

  asset<const T extends string>(id: T) {
    const indices = Uint32Array.from(this.colors, (_, i) => i);
    const uvsColors = new Float32Array(indices.length * 4);
    const words = new Uint32Array(uvsColors.buffer);
    this.colors.forEach((color, i) => {
      words[4 * i + 2] = 0xfe000000 | (color >> 16) | (color & 0xff00) | ((color & 255) << 16);
      uvsColors[4 * i + 3] = -1;
    });
    return defineAsset({
      id, source: { kind: "procedural", mesh: {
        name: id, positions: Float32Array.from(this.positions),
        normals: Float32Array.from(this.normals), uvsColors, indices,
      } },
    });
  }
}

const circle = (n: number, y: number, r: number, seed = 0, rough = 0): Ring =>
  Array.from({ length: n }, (_, i): Point => {
    const theta = 2 * Math.PI * i / n + seed * 0.06;
    const radius = r * (1 + rough * Math.sin(i * 31.7 + seed * 5.61));
    return [radius * Math.cos(theta), y, radius * Math.sin(theta)];
  });

function conifer() {
  const pine = new Solid();
  pine.connect(circle(5, 0, 0.028), circle(5, 0.73, 0.017), 0x775040);
  for (let i = 0; i < 4; i++) {
    const y = 0.18 + i * 0.167;
    const radius = 0.227 - i * 0.038;
    const bough = circle(9, y, radius, i * 6.2, 0.17).map(([x, h, z], k): Point =>
      [x, h + 0.032 * Math.sin(k * 7.9 + i), z]);
    pine.cap(bough, [0, y + 0.073, 0], false, 0x414f51);
    const top = i === 3 ? 1 : y + 0.425;
    const tint = [0x93a7a7, 0xa8bbad, 0xcdd5c3, 0xfff9d3][i];
    pine.cap(bough, [0.009, top, 0.003], true, tint);
  }
  return pine.asset("pine");
}

function cliff() {
  const cliff = new Solid();
  const shelves = [0, 0.25, 0.298, 0.32, 0.71, 0.745, 0.934, 1];
  const widths = [1.06, 1, 0.96, 0.92, 0.89, 0.96, 0.89, 0.76];
  const colors = [0x998499, 0xbfaea5, 0x9c8b8a, 0xe1c8ba, 0xd8c5bc, 0xffedda, 0xfff6df];
  let last: Ring = [];
  for (const [i, h] of shelves.entries()) {
    const ring = circle(9, h, widths[i] ?? 1, 0.7 * h, 0.127).map(([x, y, z], k): Point =>
      [x + h * 0.08, y + x * 0.035 + Math.sin(k * 2.52) * 0.017, z]);
    if (i > 0) cliff.connect(last, ring, colors[i - 1], colors[i - 1]);
    last = ring;
  }
  cliff.cap(last, [0, 1.014, 0], true, 0xfff4da);
  return cliff.asset("bluff");
}

function ridge() {
  const mountain = new Solid();
  let last: Ring = [];
  for (const [i, h] of [0, 0.23, 0.44, 0.59, 0.69, 0.83, 0.96].entries()) {
    const ring = circle(17, h, 1 - 0.93 * h, h * 1.05, 0.24).map(([x, y, z], k): Point => [
      x - h * h * 0.19, y + Math.sin(k * 5.19 + i) * (i === 4 ? 0.103 : 0.052), z + h * 0.1,
    ]);
    if (i > 0) {
      if (i > 4) mountain.connect(last, ring, 0xe3eff8, 0xfff8ee);
      else if (i === 4) mountain.connect(last, ring, 0x7987a0, 0xb6c6d4);
      else mountain.connect(last, ring, 0x636f80, 0x82858c);
    }
    last = ring;
  }
  mountain.cap(last, [-0.18, 1.04, 0.08], true, 0xfffffa);
  return mountain.asset("summit");
}

export function solids() {
  const box = new Solid();
  box.slab(0, 0, 0, 1, 1, 1);
  const girder = new Solid();
  girder.slab(0, 0, 0, 1, 0.76, 0.37, 0xd4dfeb);
  girder.slab(0, 0.431, 0, 1, 0.138, 1);
  girder.slab(0, -0.431, 0, 1, 0.138, 1);
  const timber = new Solid();
  timber.slab(0, -0.356, 0, 1, 0.286, 1, 0xe0b893);
  timber.slab(0, -0.028, 0, 1, 0.365, 0.979);
  timber.slab(0, 0.329, 0, 1, 0.34, 1, 0xffe3be);
  const ring = new Solid();
  const inner = circle(28, 0, 0.428), outer = circle(28, 0, 0.5);
  ring.connect(inner, outer);
  ring.connect(outer, inner);
  const bolt = new Solid();
  const a = circle(10, -0.5, 0.5), b = circle(10, 0.5, 0.5);
  bolt.connect(a, b);
  bolt.cap(a, [0, -0.5, 0], false);
  bolt.cap(b, [0, 0.5, 0], true);
  const stone = new Solid();
  // Large grass shelves use the same mesh as shoreline boulders. Break up
  // level rims so their undersides do not make long, straight horizon seams.
  const base = circle(8, -0.42, 0.83, 2, 0.16).map(([x, y, z], i): Point =>
    [x, y + 0.12 * Math.cos(i * 1.7) - 0.07 * z, z]);
  const crest = circle(8, 0.22, 0.59, 4, 0.19).map(([x, y, z], i): Point =>
    [x, y + 0.18 * Math.sin(i * 1.43) + 0.09 * x, z]);
  stone.connect(base, crest, 0xc9bec3, 0xe1dfd0);
  stone.cap(crest, [0.16, 0.5, -0.09], true, 0xfff7e8);
  stone.cap(base, [-0.11, -0.66, 0.22], false, 0x998a91);
  return [
    box.asset("box"), girder.asset("girder"), bolt.asset("bolt"),
    stone.asset("stone"), timber.asset("timber"), ring.asset("ring"), conifer(), cliff(), ridge(),
  ];
}
