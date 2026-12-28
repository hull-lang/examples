import type { LabTableView } from "../sim/step.hull?wasm";
import type { OrbitCamera } from "../render/camera";
import type { Editor, Pin, Pillar, Support } from "../render/supports";

type Point = { x: number; y: number };
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(x, lo));

export function location(lab: LabTableView, target: Support): Point {
  if (target.kind === "pillar") return target;
  const right = target.slot >= 4;
  return {
    x: ((lab.gap[0] ?? 0) / 2 + target.inset) * (right ? 1 : -1),
    y: (right ? lab.rise[0] ?? 0 : 0) - target.depth,
  };
}

export function installed(lab: LabTableView, target: Support) {
  return Boolean((target.kind === "pin" ? lab.depth : lab.pier_depth)[target.slot]);
}

function pinAt(lab: LabTableView, p: Point, pad: number, add: boolean, drag?: number): Pin | null {
  const first = drag === undefined ? (p.x > 0 ? 4 : 0) : drag & 4;
  const x = (first ? p.x : -p.x) - (lab.gap[0] ?? 0) / 2;
  const y = (first ? lab.rise[0] ?? 0 : 0) - p.y;
  let closest: Pin | null = null;
  let distance = Math.max(0.78, pad), vacancy = -1;
  for (let slot = first; slot < first + 4; slot++) {
    const inset = lab.inset[slot] ?? 0, depth = lab.depth[slot] ?? 0;
    if (depth) {
      const d = Math.hypot(x - inset, y - depth);
      if (drag === undefined && d < distance) {
        closest = { kind: "pin", slot, inset, depth };
        distance = d;
      }
    } else if (vacancy < 0) vacancy = slot;
  }
  if (closest || !add) return closest;
  const margin = Math.max(0.65, pad);
  if (drag === undefined && (x < 0.1 - margin || x > 1.38 + margin || Math.abs(y) < 0.5
    || Math.abs(y) > 6.35 + margin || vacancy < 0)) return null;
  const slot = drag ?? vacancy;
  const inset = clamp(x, 0.1, 1.38);
  const depth = clamp(Math.abs(y), 1.15, 6.35) * (y >= 0 ? 1 : -1);
  for (let i = first; i < first + 4; i++) {
    const other = lab.depth[i] ?? 0;
    if (i !== slot && other && Math.abs(other - depth) < 1.13
      && Math.abs((lab.inset[i] ?? 0) - inset) < 1.13) return null;
  }
  return { kind: "pin", slot, inset, depth };
}

function pierAt(lab: LabTableView, p: Point, pad: number, add: boolean, drag?: Pillar): Pillar | null {
  const gap = lab.gap[0] ?? 0, rise = lab.rise[0] ?? 0, river = lab.river[0] ?? 0;
  let closest: Pillar | null = null;
  let distance = Math.max(1.17, pad), vacancy = -1;
  let left = -gap / 2 + 2.6, right = -left;
  // Use the grabbed point on the first move, before a new pier has a station.
  const startX = drag?.x ?? p.x;
  for (let slot = 0; slot < 3; slot++) {
    if (slot === drag?.slot) continue;
    const depth = lab.pier_depth[slot] ?? 0;
    if (!depth) {
      if (vacancy < 0) vacancy = slot;
      continue;
    }
    const t = lab.pier_t[slot] ?? 0;
    const x = (t - 0.5) * gap, y = t * rise - depth;
    const d = Math.hypot(p.x - x, p.y - clamp(p.y, river + 0.4, y));
    if (drag === undefined && d < distance) {
      closest = { kind: "pillar", slot, x, y };
      distance = d;
    }
    if (x > startX) right = Math.min(right, x - 3.8);
    else left = Math.max(left, x + 3.8);
  }
  if (closest || !add) return closest;
  const x = clamp(p.x, left, right), grade = (x / gap + 0.5) * rise;
  if (drag === undefined && (vacancy < 0 || x !== p.x || p.y > grade + 0.25 || p.y < river - 0.55)) return null;
  const y = clamp(p.y, Math.max(grade - 7.5, river + 2.6), grade - 0.9);
  return { kind: "pillar", slot: drag?.slot ?? vacancy, x, y };
}

export function pickSupport(
  camera: OrbitCamera, lab: LabTableView, mode: Editor["mode"], ndc: Point, touchRadius = 0,
): Support | null {
  const p = camera.wallPoint(ndc.x, ndc.y);
  if (!p) return null;
  const edge = touchRadius && camera.wallPoint(ndc.x, ndc.y + touchRadius);
  const pad = edge ? Math.min(1.9, Math.hypot(edge.x - p.x, edge.y - p.y)) : 0;
  return pinAt(lab, p, pad, mode === "pins") ?? pierAt(lab, p, pad, mode === "pillars");
}

export function dragSupport(lab: LabTableView, p: Point, target: Support) {
  return target.kind === "pin" ? pinAt(lab, p, 0, true, target.slot) : pierAt(lab, p, 0, true, target);
}
