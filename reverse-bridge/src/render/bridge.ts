import { drawSupports, type Editor } from "./supports";
import { HULL_LAYOUT, type HullTables } from "../sim/step.hull?wasm";
import type { Place } from "./geometry";

const palette = [0x7f9fba, 0x24dab0, 0xffb323, 0xff2347];
const timber = [0xcd904e, 0xe9b771, 0xdfa865, 0xcf985b, 0xe7b679, 0xe4ae68];
const sides = [-1, 1];
const lumber = [0xc0773b, 0xf3af5f, 0xffb323, 0xff2347];
const truck = HULL_LAYOUT.tables.Joints.capacity / HULL_LAYOUT.tables.Trial.capacity;

export function stressColor(ratio: number, wood = false) {
  const ramp = wood ? lumber : palette;
  const f = Math.min(3, Math.abs(ratio) * 3);
  const i = Math.floor(f), t = f - i;
  const a = ramp[i] ?? 0xff2347, b = ramp[i + 1] ?? a;
  const channel = (k: number) => Math.round(((a >> k) & 255) * (1 - t) + ((b >> k) & 255) * t);
  return (channel(16) << 16) | (channel(8) << 8) | channel(0);
}

// A short mint line retracts to each socket when an optimizer deletes an
// edge. Damage in the same design only emits the physical fracture effects.
function cutTrails(place: Place) {
  const slots = HULL_LAYOUT.tables.Beams.capacity / HULL_LAYOUT.tables.Trial.capacity;
  const ends = new Int32Array(slots);
  const lastX = new Float32Array(truck), lastY = new Float32Array(truck);
  const marks: { ax: number; ay: number; dx: number; dy: number; angle: number; length: number; time: number }[] = [];
  let version = 0;
  return (tables: HullTables, x: Float32Array, y: Float32Array, dt: number) => {
    const { Lab, Beams } = tables;
    const current = Lab.edition[0] ?? 0;
    if (!current) marks.length = 0;
    const cut = dt > 0 && current > version && (Lab.dropped[0] ?? 0) > 0;
    for (let i = 0; i < slots; i++) {
      const previous = ends[i] ?? 0;
      const pair = 1 + (Beams.a[i] ?? 0) * truck + (Beams.b[i] ?? 0);
      if (cut && previous && (!Beams.stock[i] || previous !== pair)) {
        const a = Math.floor((previous - 1) / truck), b = (previous - 1) % truck;
        const ax = lastX[a] ?? 0, ay = lastY[a] ?? 0;
        const dx = (lastX[b] ?? 0) - ax, dy = (lastY[b] ?? 0) - ay;
        marks.push({ ax, ay, dx, dy, angle: Math.atan2(dy, dx), length: Math.hypot(dx, dy), time: 0 });
      }
      ends[i] = Beams.kind[i] && Beams.kind[i] !== 5 ? pair : 0;
    }
    lastX.set(x.subarray(0, truck));
    lastY.set(y.subarray(0, truck));
    version = current;
    let count = 0;
    for (const mark of marks) {
      mark.time += dt;
      if (mark.time >= 0.32) continue;
      marks[count++] = mark;
      const fade = 1 - mark.time / 0.32, fraction = 0.5 * fade ** 2;
      for (const side of sides) {
        const z = side * 1.58;
        for (const end of sides) {
          const u = 0.5 + 0.5 * end * (1 - fraction);
          place("box", mark.ax + mark.dx * u, mark.ay + mark.dy * u, z,
            mark.length * fraction, 0.074 * fade, 0.074 * fade, 0x60ffd5, mark.angle, 0, 0.4, 0, fade);
        }
      }
    }
    marks.length = count;
  };
}

export function createBridge(place: Place) {
  const cuts = cutTrails(place);
  const x = new Float32Array(truck + 1), y = new Float32Array(truck + 1), joints = new Uint8Array(truck);
  return function bridge(tables: HullTables, alpha: number, editor: Editor, pixel: number, dt: number) {
    const { Transforms: t, Trial, Lab, Beams: beams, SurfaceMaterials: mat } = tables;
    const bays = Lab.bays[0] ?? 0, sockets = 2 * bays + 1;
    const mass = Lab.mass[0] ?? 1.8;
    const chassis = mass >= 12 ? "titan" : mass > 6 ? "dumper" : "rover";
    const hauler = chassis === "rover" && mass > 3;
    const clearanceHeight = chassis === "titan" ? 4.05 : chassis === "dumper" ? 3.32 : 2.91;
    const old = 1 - alpha;
    const woodRoad = ((Lab.materials[0] ?? 0) & 3) === 1;
    joints.fill(0);
    for (let i = 0; i <= truck; i++) {
      x[i] = old * (t.prev_pos_x[i] ?? 0) + alpha * (t.pos_x[i] ?? 0);
      y[i] = old * (t.prev_pos_y[i] ?? 0) + alpha * (t.pos_y[i] ?? 0);
    }
    cuts(tables, x, y, dt);
    for (let i = 0; i < (Trial.end_slot[0] ?? 0); i++) {
      const role = HULL_LAYOUT.enums.Member[beams.kind[i] ?? 0];
      if (role === "Empty" || role === "Snapped") continue;
      const wood = role === "Timber" || (woodRoad && role === "Deck"), cable = role === "Cable";
      const a = beams.a[i] ?? 0, b = beams.b[i] ?? 0;
      const ax = x[a] ?? 0, ay = y[a] ?? 0;
      const dx = (x[b] ?? 0) - ax, dy = (y[b] ?? 0) - ay;
      const len = Math.hypot(dx, dy);
      if (len < 0.005 || Math.max(ay, ay + dy) < (Lab.river[0] ?? 0) - 3) continue;
      joints[a] = joints[b] = 1;
      const angle = Math.atan2(dy, dx);
      const stress = Math.abs(beams.stress[i] ?? 0);
      const tint = stressColor(stress, wood), glow = Math.min(0.85, 0.04 + stress ** 2 * 0.74);
      const gauge = Math.sqrt(beams.gauge[i] ?? 1);
      const w = cable ? 0.052 + gauge * 0.047 : (wood ? 0.138 : 0.105) + gauge * 0.127;
      const mx = ax + dx * 0.5, my = ay + dy * 0.5;
      for (const side of sides) {
        const z = side * 1.58;
        const material = cable ? 4 : wood ? 5 : 3;
        if (role === "Deck") {
          place(wood ? "timber" : "girder", mx, my - 0.18, z, len + 0.02, w + 0.187, 0.26, tint, angle, 0,
            mat.roughness[material], mat.metallic[material], glow);
          place("box", mx, my + 0.072, z, len * 0.99, 0.087, 0.218, 0xf4bb40, angle);
        } else {
          place(cable ? "box" : wood ? "timber" : "girder", mx, my, z, len, w, w * 0.87, tint, angle, 0,
            mat.roughness[material], mat.metallic[material], glow);
          if (wood && len > 1.1) {
            for (const u of [0.33 / len, 1 - 0.33 / len]) {
              place("box", ax + dx * u, ay + dy * u, z, 0.088, w * 1.07, w * 0.93,
                0x493d36, angle, 0, 0.49, 0.27);
            }
          }
        }
      }
      if (role === "Deck") {
        const planks = Math.max(2, Math.round((beams.rest[i] ?? 2) / 0.48));
        for (let j = 0; j < planks; j++) {
          const u = (j + 0.5) / planks;
          place("box", ax + dx * u, ay + dy * u - 0.074, 0, len / planks * 0.977, 0.148, 3.04,
            timber[(j + i * 3) % timber.length], angle, 0, mat.roughness[2], mat.metallic[2]);
        }
      }
    }
    for (let j = 0; j < truck; j++) {
      if (!joints[j] || (j >= sockets && j < sockets + 11)) continue;
      const cx = x[j] ?? 0, cy = (y[j] ?? 0) - (j <= bays ? 0.115 : 0);
      // Web joints can move or be split far from their original bay.
      // Only place a lateral tie where the current road has cab clearance.
      let clearance = true;
      if (j > bays) {
        for (let k = 0; k < bays; k++) {
          if (beams.kind[k] !== 1) continue;
          const end = beams.b[k] ?? k;
          const left = x[k] ?? 0, right = x[end] ?? 0;
          if (cx < left || cx > right || right <= left) continue;
          const t = (cx - left) / (right - left);
          const road = (y[k] ?? 0) * (1 - t) + (y[end] ?? 0) * t;
          if (cy > road - 0.4 && cy < road + clearanceHeight) clearance = false;
        }
      }
      if (clearance) {
        place("box", cx, cy - (j <= bays ? 0.18 : 0), 0, 0.195, 0.204, 3.19,
          woodRoad ? 0x99532e : 0x405569, 0, 0, woodRoad ? 0.78 : 0.4, woodRoad ? 0.02 : 0.68);
      }
      for (const side of sides) {
        place("bolt", cx, cy, side * 1.61, 0.43, 0.32, 0.43, 0x294259, 0, 0, 0.49, 0.65, 0, Math.PI / 2);
        place("bolt", cx, cy, side * 1.8, 0.208, 0.129, 0.208, 0xd8e4ee, 0, 0, 0.31, 0.7, 0, Math.PI / 2);
      }
    }

    drawSupports(place, tables, editor, pixel);

    const a = (t.prev_roll[truck] ?? 0) * old + (t.roll[truck] ?? 0) * alpha;
    const wheel = (t.prev_pitch[truck] ?? 0) * old + (t.pitch[truck] ?? 0) * alpha;
    const c = Math.cos(a), s = Math.sin(a);
    // Model origins are at the contact patch at static spring compression.
    const ride = chassis === "titan" ? 1.678 : chassis === "dumper" ? 1.218 : hauler ? 1.078 : 0.958;
    const bx = (x[truck] ?? 0) + ride * s, by = (y[truck] ?? 0) - ride * c;
    if (by < (Lab.river[0] ?? 0) - 4) return;
    const size = hauler ? 1.12 : 1;
    place(chassis, bx, by, 0, size, size, size, 0xffffff, a, 0, -1, -1, 0, 0, wheel);
    if (hauler) {
      const px = bx - 1.49 * c - 2.105 * s, py = by - 1.49 * s + 2.105 * c;
      place("box", px, py, 0, 1.2, 1.16, 1.77, 0xc54b26, a, 0, 0.52, 0.24);
      for (const side of sides) {
        place("box", px + side * 0.38 * c, py + side * 0.38 * s, 0, 0.14, 1.21, 1.81, 0x2d3e4b, a);
        place("box", px, py, side * 0.89, 0.52, 0.21, 0.04, 0xffce4a, a);
      }
    }
  };
}
