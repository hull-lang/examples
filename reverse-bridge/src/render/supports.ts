import type { HullTables } from "../sim/step.hull?wasm";
import type { Place } from "./geometry";

export type Pin = { kind: "pin"; slot: number; inset: number; depth: number };
export type Pillar = { kind: "pillar"; slot: number; x: number; y: number };
export type Support = Pin | Pillar;
export type Editor = { mode: "view" | "pins" | "pillars"; hover: Support | null; dragging: boolean };

const sides = [-1, 1];
const mint = 0x45ffd3;

function mast(place: Place, x: number, base: number, top: number) {
  for (const side of sides) {
    const z = side * 1.58;
    place("girder", x, (top + base) / 2, z, top - base, 0.38, 0.34, 0x506982, Math.PI / 2, 0, 0.34, 0.64);
    const sections = Math.ceil((top - base) / 2.65);
    for (let i = 1; i < sections; i++) {
      const seam = base + i * (top - base) / sections;
      place("box", x, seam, z, 0.49, 0.43, 0.41, 0x8da0a9, 0, 0, 0.42, 0.6);
      place("box", x, seam, z, 0.53, 0.13, 0.44, 0x273c54, 0, 0, 0.36, 0.63);
    }
    place("box", x, base + 0.19, z, 0.57, 0.38, 0.5, 0x394e63, 0, 0, 0.37, 0.65);
    place("box", x, top + 0.205, z, 0.31, 0.17, 0.36, 0xfa7a39, 0, 0, 0.44, 0.18, 0.73);
  }
}

function marker(place: Place, x: number, y: number, z: number, size: number, color: number) {
  place("ring", x, y, z, size, 1, size, color, 0, 0, 0.33, 0.14, 1, Math.PI / 2);
}

function grip(place: Place, x: number, y: number, z: number, size: number, color: number) {
  marker(place, x, y, z - 0.025 * Math.sign(z), size * 1.12, 0x142939);
  marker(place, x, y, z, size, color);
  for (let i = 0; i < 4; i++) {
    const angle = i * Math.PI / 2;
    const dx = Math.cos(angle), dy = Math.sin(angle);
    for (const sign of sides) {
      const cx = x + size * (0.68 * dx - 0.049 * sign * dy);
      const cy = y + size * (0.68 * dy + 0.049 * sign * dx);
      place("box", cx, cy, z, size * 0.17, size * 0.063, 0.046, color,
        angle - sign * Math.PI / 4, 0, 0.36, 0.1, 1);
    }
  }
}

export function drawSupports(place: Place, { Lab, Trial }: HullTables, editor: Editor, pixel: number) {
  const half = (Lab.gap[0] ?? 0) / 2, rise = Lab.rise[0] ?? 0, river = Lab.river[0] ?? 0;
  const tower = Trial.tower[0] ?? 0, pylon = Trial.pylon[0] ?? 0;
  const highlight = editor.dragging ? 0xffb139 : mint;
  const size = Math.min(3.7, Math.max(1.52, 25 * pixel));
  const pin = editor.hover?.kind === "pin" ? editor.hover : null;
  for (const bank of sides) {
    const edge = half * bank, level = bank > 0 ? rise : 0, first = bank > 0 ? 4 : 0;
    if (tower > 0) mast(place, edge, level, level + tower);
    let highest = 0;
    for (let slot = first; slot < first + 4; slot++) {
      const hover = pin?.slot === slot ? pin : null;
      const depth = hover?.depth ?? Lab.depth[slot] ?? 0;
      if (!depth) continue;
      const inset = hover?.inset ?? Lab.inset[slot] ?? 0;
      const px = (half + inset) * bank, py = level - depth;
      highest = Math.max(highest, -depth);
      for (const side of sides) {
        const scale = hover ? 1.09 : 1;
        place("anchor_pin", px, py, side * 1.92, scale, scale, scale,
          hover ? 0xaaffde : 0xffffff, 0, side > 0 ? 0 : Math.PI, -1, -1, hover ? 0.6 : 0);
        if (hover) grip(place, px, py, side * 2.62, size, highlight);
      }
    }
    for (const side of sides) {
      // Raised tiebacks rest on concrete cheeks outside the driving lane.
      if (highest > 0) {
        const h = highest + 0.62;
        const cx = edge + bank * 0.87;
        place("box", cx, level + h / 2, side * 1.73, 2.02, h, 0.29, 0xb6ab95);
        place("box", cx, level + h, side * 1.73, 2.12, 0.16, 0.37, 0x465967);
        place("box", cx + bank * 0.91, level + h / 2, side * 1.74, 0.18, h, 0.38, 0x64727d);
      }
      if (editor.mode === "pins") {
        for (const sign of sides) {
          for (const d of [0.03, 1.61]) {
            place("box", edge + bank * d, level + sign * 3.77, side * 1.97,
              0.057, 5.96, 0.053, mint, 0, 0, 0.37, 0.1, 0.86);
          }
          for (let k = 1; k < 8; k++) {
            place("box", edge + bank * 0.2, level + sign * k * 0.92, side * 1.97,
              0.29, 0.048, 0.053, mint, 0, 0, 0.37, 0.1, 0.86);
          }
        }
      }
    }
  }

  const pier = editor.hover?.kind === "pillar" ? editor.hover : null;
  for (let slot = 0; slot < 3; slot++) {
    const hover = pier?.slot === slot ? pier : null;
    const depth = Lab.pier_depth[slot] ?? 0, t = Lab.pier_t[slot] ?? 0;
    if (!depth && !hover) continue;
    const x = hover?.x ?? (t - 0.5) * 2 * half;
    const cap = hover?.y ?? t * rise - depth;
    const ghost = !depth;
    place("river_pillar", x, river, 0, 1, (cap - river) / 10, 1,
      ghost ? 0x61ffda : 0xffffff, 0, 0, -1, -1, ghost ? 0.39 : 0);
    if (pylon && depth) mast(place, x, cap, t * rise + pylon);
    for (const side of sides) {
      const z = 2.18 * side;
      place("bolt", x, cap, z, 0.58, 0.19, 0.58, 0x243849, 0, 0, 0.37, 0.64, 0, Math.PI / 2);
      if (hover) {
        grip(place, x, cap, 2.33 * side, size, highlight);
        place("box", x, (cap + river) / 2, side * 2.75, 0.047, cap - river, 0.047, highlight, 0, 0, 0.5, 0, 0.8);
      } else if (editor.mode === "pillars") marker(place, x, cap, 2.29 * side, 1.12, mint);
      else marker(place, x, cap, 2.29 * side, 0.54, 0xffb139);
    }
  }
  if (editor.mode === "pillars") {
    // A survey line just under the deck marks the available span.
    const count = Math.floor((half * 2 - 5.2) / 1.25);
    for (let k = 0; k <= count; k++) {
      const x = (k / count - 0.5) * (2 * half - 5.2);
      const y = (x / (2 * half) + 0.5) * rise - 0.9;
      for (const side of sides) {
        place("box", x, y, side * 2.21, 0.55, 0.05, 0.05, mint, Math.atan2(rise, half * 2), 0, 0.3, 0, 0.85);
      }
    }
  }
}
