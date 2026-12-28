import { HULL_LAYOUT, type HullProgram } from "./sim/main.hull?wasm";
import { createScout, survey, type DNA } from "./scout";

const scouts = new WeakMap<HullProgram, ReturnType<typeof createScout>>();

function worldDNA({ Bodies: b, System }: HullProgram["tables"], i: number): DNA {
  const flora = b.flora_kind[i] ?? 0;
  return [
    Number((b.density[i] ?? 0) > 0), Number((System.star_count[0] ?? 1) > 1),
    b.liquid[i] ?? 0, b.aurora_strength[i] ?? 0, b.weather_intensity[i] ?? 0,
    Number(b.climate[i] === 7), flora > 0 && flora < 5 ? 0.5 + 0.5 * (b.biolum_strength[i] ?? 0) : 0,
    b.equilibrium_k[i] ?? 0,
  ];
}

// Byte 2 is zero on a new chart. Preserve the low flags and density,
// and leave the selection, visibility fade and hover geometry alone.
export function updateScout(prog: HullProgram) {
  const scout = scouts.get(prog);
  const { ChartNodes: nodes, Bodies } = prog.tables;
  if (!scout || (nodes.flags[0] ?? 0) >>> 16) return;
  for (let i = 0; i < nodes.len; i++) {
    const flags = (nodes.flags[i] ?? 0) & 65535;
    let best = 0;
    if (flags & 8) {
      for (let j = 0; j < 24; j++) {
        if (Bodies.radius[j]) best = Math.max(best, scout.score(worldDNA(prog.tables, j)));
      }
    } else {
      const binary = (flags >> 4) & 1;
      for (let j = 0; j < (nodes.planet_count[i] ?? 0); j++) {
        best = Math.max(best, scout.score(survey(prog.actions.chart_dna(i, j), binary)));
      }
    }
    nodes.flags[i] = flags | ((1 + Math.round(254 * best)) << 16);
  }
}

const B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
const TOKEN_MASK = [0x6a, 0x9f, 0x3c, 0xd4, 0x51, 0xe8, 0x27, 0xb3, 0x85, 0x1e, 0xc2, 0x49, 0x76, 0xaf] as const;

function isValidSlot(slot: number): boolean {
  return (slot >= 0 && slot <= 5) || (slot >= 8 && slot <= 13) || (slot >= 16 && slot <= 21) || slot === 24 || slot === 25;
}

function tokenChecksum(bytes: Uint8Array, len: number): number {
  let h = 0x81;
  for (let i = 0; i < len; i++) {
    h = (((h ^ (bytes[i] ?? 0)) * 0x1000193) >>> 0) & 255;
  }
  return h;
}

function toBase64Url(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i += 3) {
    const a = bytes[i] ?? 0;
    const b = bytes[i + 1] ?? 0;
    const c = bytes[i + 2] ?? 0;
    const rem = bytes.length - i;
    out += B64[a >> 2];
    out += B64[((a & 3) << 4) | (b >> 4)];
    if (rem > 1) out += B64[((b & 15) << 2) | (c >> 6)];
    if (rem > 2) out += B64[c & 63];
  }
  return out;
}

function fromBase64Url(token: string): Uint8Array | undefined {
  if (!/^[A-Za-z0-9_-]+$/.test(token) || token.length % 4 === 1) return;
  const out = new Uint8Array((token.length * 3) >> 2);
  let pos = 0;
  for (let i = 0; i < token.length; i += 4) {
    const v0 = B64.indexOf(token[i] ?? "");
    const v1 = B64.indexOf(token[i + 1] ?? "");
    const v2 = i + 2 < token.length ? B64.indexOf(token[i + 2] ?? "") : -1;
    const v3 = i + 3 < token.length ? B64.indexOf(token[i + 3] ?? "") : -1;
    if (v0 < 0 || v1 < 0 || (i + 2 < token.length && v2 < 0) || (i + 3 < token.length && v3 < 0)) return;
    if (v2 < 0 && (v1 & 15) !== 0) return;
    if (v3 < 0 && v2 >= 0 && (v2 & 3) !== 0) return;
    out[pos++] = (v0 << 2) | (v1 >> 4);
    if (v2 >= 0) out[pos++] = ((v1 & 15) << 4) | (v2 >> 2);
    if (v3 >= 0) out[pos++] = ((v2 & 3) << 6) | v3;
  }
  return out;
}

// Compact lossless query-param address (?w=<token>) encoding all 2^96 × 26 worlds
// cleanly without exposing raw sector coordinates in the URL.
export function encodeAddress(sx: number, sy: number, sz: number, slot: number): string {
  const x = sx | 0;
  const y = sy | 0;
  const z = sz | 0;
  const s = isValidSlot(slot | 0) ? (slot | 0) : 0;
  const inRange = (limit: number) =>
    x >= -limit && x < limit && y >= -limit && y < limit && z >= -limit && z < limit;
  const widthCode = inRange(128) ? 0 : inRange(32768) ? 1 : 2;
  const width = 1 << widthCode;
  const raw = new Uint8Array(2 + 3 * width);
  const view = new DataView(raw.buffer);
  raw[0] = (widthCode << 5) | s;
  const coords = [x, y, z] as const;
  for (let i = 0; i < 3; i++) {
    const v = coords[i] ?? 0;
    const off = 1 + i * width;
    if (width === 1) view.setInt8(off, v);
    else if (width === 2) view.setInt16(off, v, true);
    else view.setInt32(off, v, true);
  }
  raw[raw.length - 1] = tokenChecksum(raw, raw.length - 1);
  for (let i = 0; i < raw.length; i++) raw[i] = (raw[i] ?? 0) ^ (TOKEN_MASK[i] ?? 0);
  return "?w=" + toBase64Url(raw);
}

export function readAddress(search: string): [number, number, number, number] | undefined {
  if (search === "" || search === "?") return [0, 0, 0, 0];
  if (!search.startsWith("?")) return;
  const query = new URLSearchParams(search.slice(1));
  const token = query.get("w");
  if (!token) return;
  const raw = fromBase64Url(token);
  if (!raw || raw.length < 5 || raw.length > 14) return;
  for (let i = 0; i < raw.length; i++) raw[i] = (raw[i] ?? 0) ^ (TOKEN_MASK[i] ?? 0);
  const header = raw[0] ?? 0;
  const widthCode = header >> 5;
  const slot = header & 31;
  if (widthCode > 2 || !isValidSlot(slot)) return;
  const width = 1 << widthCode;
  if (raw.length !== 2 + 3 * width) return;
  if (raw[raw.length - 1] !== tokenChecksum(raw, raw.length - 1)) return;
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const readCoord = (idx: number) => {
    const off = 1 + idx * width;
    if (width === 1) return view.getInt8(off);
    if (width === 2) return view.getInt16(off, true);
    return view.getInt32(off, true);
  };
  return [readCoord(0), readCoord(1), readCoord(2), slot];
}

// Each onset, nucleus and ending has its own bit range. The 20-bit
// stem and 12-bit catalogue designation encode an entire stellar seed.
// The signed sector coordinates remain the canonical address.
const ONSETS = "b br c cr d dr f fl g gl h j k l m n p pr r s sh st t th tr v w z ch ph sk cl".split(" ");
const VOWELS = "a e i o u ae ai au".split(" ");
const ENDINGS = "ra re ria ris rion lon lla lis nor nus na nea ssa sor thos va".split(" ");
const ORDINALS = ["I", "II", "III", "IV", "V", "VI"];

export function systemName(star: number, x: number, y: number, z: number): string {
  if (x === 0 && y === 0 && z === 0) return "Meridian";
  const onset = ONSETS[star & 31];
  if (onset === undefined) throw new Error("Missing stellar onset");
  const root = onset.toUpperCase().slice(0, 1) + onset.slice(1) + VOWELS[(star >>> 5) & 7]
    + ONSETS[(star >>> 8) & 31] + VOWELS[(star >>> 13) & 7] + ENDINGS[(star >>> 16) & 15];
  const number = ((star >>> 20) & 1023) + 1;
  switch (star >>> 30) {
    case 0: return root + "-" + String(number).padStart(2, "0");
    case 1: return "HD-" + (9000 + number) + " " + root;
    case 2: return root + "-" + String.fromCharCode(65 + ((number - 1) >> 6)) + ((number - 1) % 64 + 1);
    default: return "Gl " + number + " " + root;
  }
}

function planetName(star: string, slot: number) {
  const ordinal = ORDINALS[slot & 7];
  if (!ordinal) throw new Error("Invalid planetary orbit " + slot);
  if (star === "Meridian") return "Meridian-" + ((slot & 7) + 1) + (slot >= 16 ? "b" : slot >= 8 ? "a" : "");
  return star + " " + ordinal + (slot >= 16 ? " b" : slot >= 8 ? " a" : "");
}

const ORBITAL_CLASSES = ["Oceanic", "Glacial", "Volcanic", "Rocky", "Exotic", "Rocky", "Oceanic", "Gas Giant"] as const;

const GEOLOGY = [
  "Oceanic fjord",
  "Glacial peaks",
  "Volcanic caldera",
  "Terraced mesas",
  "Karst spires",
  "Cratered highlands",
  "Tropical archipelago",
  "Gas giant",
];
function geologyName(kind: number, key: number) {
  if (kind === 7 && (key & 3) === 1) return "Ice giant";
  return GEOLOGY[kind] ?? "Uncharted";
}
const LIQUIDS = ["Arid", "Water ocean", "Emerald brine", "Amber methane", "Magma sea"];
const WEATHER = ["Clear", "Rain", "Snow", "Dust storm", "Ashfall", "Spore fall", "Methane rain", "Sulfur mist"];
const SPECTRAL = [
  "M-Class Red", "K-Class Amber", "G-Class Gold", "F-Class Ivory",
  "A-Class White", "B-Class Azure", "O-Class Supergiant",
  "Red Giant", "White Dwarf", "Neutron Pulsar",
];

function measure(km: number) {
  const abs = Math.abs(km);
  const sign = km < 0 ? "-" : "";
  if (abs < 1) return sign + Math.round(abs * 1000) + " m";
  if (abs >= 9.46073e10) return sign + (abs / 9.46073e12).toFixed(2) + " ly";
  if (abs >= 1e9) return sign + (abs / 1e9).toFixed(2) + " Tm";
  if (abs >= 1e6) return sign + (abs / 1e6).toFixed(2) + " Gm";
  if (abs >= 1000) return sign + (abs / 1000).toFixed(2) + " Mm";
  return sign + abs.toFixed(abs < 10 ? 2 : 1) + " km";
}

interface SystemPip {
  slot: number;
  screenX: number;
  screenY: number;
  onScreen: boolean;
  offAxisAngle: number;
  rotation: number;
  locked: boolean;
  label: string;
  labelX: number;
  labelY: number;
  eta: string;
}

// The simulation owns visibility and selection. Reuse each row between
// frames so Solid keeps the pointer target alive through a click.
const projections = new WeakMap<HullProgram, { mask: number; pips: SystemPip[]; tick: number; star: number; scanned: boolean }>();

export function projectSystemPips(prog: HullProgram, width: number, height: number) {
  const mask = prog.actions.system_pips();
  if (!mask || width <= 0 || height <= 0) return;
  const { Flight: f, Bodies: b, System: s } = prog.tables;
  const home = f.home[0] ?? 0;
  const radius = (b.radius[home] ?? 0) + (f.height[0] ?? 0);
  const cx = width / 2, cy = height / 2;
  const fx = cx * (f.focal[0] ?? 0) / (f.aspect[0] ?? width / height);
  const fy = cy * (f.focal[0] ?? 0);
  const star = s.star[0] ?? 0;
  const systemScanned = star !== 0 && (f.scanned_star[0] ?? 0) === star;
  const scanPulse = f.scan_pulse[0] ?? 0;
  const waveR = 1.45 * (1 - scanPulse);
  let view = projections.get(prog);
  if (!view || view.mask !== mask || view.star !== star) {
    const pips: SystemPip[] = [];
    for (let slot = 0; slot < 27; slot++) {
      if (mask & (1 << slot)) pips.push({
        slot, screenX: 0, screenY: 0, onScreen: false, offAxisAngle: 0, rotation: 0,
        locked: false, label: "", labelX: 0, labelY: 0, eta: "",
      });
    }
    view = { mask, pips, tick: -1, star, scanned: false };
    projections.set(prog, view);
  }
  // Match center() and project() in scene/common.wgsl, including the
  // floating origin, padded vec3 lanes and the render target's aspect.
  const tick = Math.floor((f.time[0] ?? 0) * 10);
  const refreshScan = view.scanned !== systemScanned || scanPulse > 0.001;
  for (const pip of view.pips) {
    const j = pip.slot;
    const x = (b.pos[4 * j] ?? 0) - (b.pos[4 * home] ?? 0) - (f.normal[0] ?? 0) * radius;
    const y = (b.pos[4 * j + 1] ?? 0) - (b.pos[4 * home + 1] ?? 0) - (f.normal[1] ?? 0) * radius;
    const z = (b.pos[4 * j + 2] ?? 0) - (b.pos[4 * home + 2] ?? 0) - (f.normal[2] ?? 0) * radius;
    const right = x * (f.right[0] ?? 0) + y * (f.right[1] ?? 0) + z * (f.right[2] ?? 0);
    const up = x * (f.up[0] ?? 0) + y * (f.up[1] ?? 0) + z * (f.up[2] ?? 0);
    const depth = x * (f.forward[0] ?? 0) + y * (f.forward[1] ?? 0) + z * (f.forward[2] ?? 0);
    const dx = right * fx, dy = -up * fy;
    const locked = f.lock_slot[0] === j;
    pip.offAxisAngle = Math.atan2(Math.hypot(right, up), depth);
    pip.onScreen = depth > 0 && Math.abs(dx) <= cx * depth && Math.abs(dy) <= cy * depth;
    pip.rotation = Math.atan2(dy, dx);
    if (pip.onScreen) {
      pip.screenX = cx + dx / depth;
      pip.screenY = cy + dy / depth;
    } else {
      // Intersect the bearing with the inset viewport, even behind the eye.
      const u = Math.cos(pip.rotation), v = Math.sin(pip.rotation);
      const scale = Math.max(Math.abs(u) / Math.max(1, cx - 20), Math.abs(v) / Math.max(1, cy - 24));
      pip.screenX = cx + u / scale;
      pip.screenY = cy + v / scale;
    }
    if (view.tick !== tick || pip.locked !== locked || refreshScan) {
      const km = Math.hypot(x, y, z);
      const ordinal = j >= 24 ? "AB"[j - 24] : ORDINALS[j & 7] + (j >= 16 ? "b" : j >= 8 ? "a" : "");
      const ndcR = Math.hypot((pip.screenX - cx) / Math.max(1, height), (pip.screenY - cy) / Math.max(1, height));
      const revealed = systemScanned && (scanPulse <= 0.02 || ndcR <= waveR);
      if (revealed) {
        const kind = j >= 24
          ? SPECTRAL[(j === 24 ? s.spectral : s.spectral2)[0] ?? 0]
          : ORBITAL_CLASSES[b.climate[j] ?? 0];
        pip.label = ordinal + " · " + kind + " · " + measure(km);
      } else {
        pip.label = ordinal + " · " + measure(km);
      }
      // Estimate a full-boost crossing until the measured speed overtakes it.
      // In the open part of a leg the speed cap scales with distance
      // from the nearest well. Each doubling costs a similar interval.
      const cruise = Math.max(1400, km / (1 + 0.5 * Math.log2(1 + km / 3000)));
      pip.eta = locked ? "ETA " + (km / Math.max(Math.abs(f.speed[0] ?? 0), cruise)).toFixed(1) + " s" : "";
      pip.locked = locked;
    }
    pip.labelY = 0;
  }
  view.tick = tick;
  view.scanned = systemScanned;

  // At a conjunction one label can cover the next glint. Keep every
  // diamond fixed and place the text in the nearest free 14px line.
  // Reserve half a monospace cell per character on either side.
  for (const pip of view.pips) {
    if (!pip.onScreen) continue;
    const half = Math.min(cx, 4 + 3.2 * pip.label.length);
    pip.labelX = Math.max(half, Math.min(width - half, pip.screenX));
    for (let distance = 21; distance < height; distance += 16) {
      const below = pip.screenY + distance, above = pip.screenY - distance;
      let down = below <= height - 8, up = above >= 8;
      for (const other of view.pips) {
        if (!other.onScreen) continue;
        if (Math.abs(other.screenX - pip.labelX) < half + 12) {
          const top = other.screenY - (other.locked ? 36 : 17);
          const bottom = other.screenY + 17;
          if (below > top && below < bottom) down = false;
          if (above > top && above < bottom) up = false;
        }
        if (other.labelY && Math.abs(other.labelX - pip.labelX) < half + 3.2 * other.label.length) {
          if (Math.abs(other.labelY - below) < 15) down = false;
          if (Math.abs(other.labelY - above) < 15) up = false;
        }
      }
      if (down || up) {
        pip.labelY = down ? below : above;
        break;
      }
    }
  }

  return { pips: view.pips };
}

function formatAu(au: number): string {
  if (au < 0.1) return au.toFixed(3) + " AU";
  if (au < 10) return au.toFixed(2) + " AU";
  if (au < 100) return au.toFixed(1) + " AU";
  return Math.round(au) + " AU";
}

export interface PlanetPreview {
  slot: number;
  name: string;
  au: number;
  orbitLabel: string;
}

export interface SectorPreview {
  idx: number;
  sx: number;
  sy: number;
  sz: number;
  starName: string;
  spectral: string;
  starCount: 1 | 2;
  isCurrent: boolean;
  planets: PlanetPreview[];
}

export function sectorSignature(prog: HullProgram): string {
  const { MapState, System } = prog.tables;
  const open = MapState.open[0] ?? 0;
  if (open !== 1) return "closed";
  return [
    MapState.cx[0] ?? 0,
    MapState.cy[0] ?? 0,
    MapState.cz[0] ?? 0,
    MapState.selected_idx[0] ?? 0,
    System.sx[0] ?? 0,
    System.sy[0] ?? 0,
    System.sz[0] ?? 0,
  ].join(":");
}

export function inspectChartNode(prog: HullProgram, idx: number): SectorPreview | undefined {
  const { ChartNodes, System } = prog.tables;
  if (!Number.isInteger(idx) || idx < 0 || idx >= ChartNodes.len) return undefined;
  const sx = ChartNodes.sx[idx] ?? 0;
  const sy = ChartNodes.sy[idx] ?? 0;
  const sz = ChartNodes.sz[idx] ?? 0;
  const star = ChartNodes.star[idx] ?? 0;
  const cls = prog.actions.star_class(star);
  const flags = ChartNodes.flags[idx] ?? 0;
  const count = ChartNodes.planet_count[idx] ?? 3;
  const starName = systemName(star, sx, sy, sz);
  const spectral = SPECTRAL[cls] ?? "G-Class Gold";
  const starCount = flags & 16 ? 2 : 1;
  const planets: PlanetPreview[] = [];
  for (let slot = 0; slot < count; slot++) {
    const au = prog.actions.chart_orbit_au(idx, slot);
    planets.push({ slot, name: planetName(starName, slot), au, orbitLabel: formatAu(au) });
  }
  return {
    idx,
    sx,
    sy,
    sz,
    starName,
    spectral,
    starCount,
    isCurrent: sx === (System.sx[0] ?? 0) && sy === (System.sy[0] ?? 0) && sz === (System.sz[0] ?? 0),
    planets,
  };
}

export function pickChartNode(
  clientX: number,
  clientY: number,
  rect: { left: number; top: number; width: number; height: number },
  tables: HullProgram["tables"],
): number {
  const { ChartNodes, MapState } = tables;
  if (rect.width <= 0 || rect.height <= 0) return -1;
  const aspect = rect.width / rect.height;
  const yaw = MapState.yaw[0] ?? 0;
  const pitch = MapState.pitch[0] ?? 0;
  const zoom = Math.max(0.18, MapState.zoom[0] ?? 1);
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const focal = 1.65;
  const localX = clientX - rect.left;
  const localY = clientY - rect.top;

  let bestIdx = -1;
  let bestScore = 34;
  for (let i = 0; i < ChartNodes.len; i++) {
    if ((ChartNodes.alpha[i] ?? 0) < 0.08) continue;
    const wx = (((ChartNodes.sx[i] ?? 0) - (MapState.cx[0] ?? 0) | 0) +
      (ChartNodes.sub_x[i] ?? 0) - (MapState.offset[0] ?? 0)) * 1.18;
    const wy = (((ChartNodes.sy[i] ?? 0) - (MapState.cy[0] ?? 0) | 0) +
      (ChartNodes.sub_y[i] ?? 0) - (MapState.offset[1] ?? 0)) * 0.76;
    const wz = (((ChartNodes.sz[i] ?? 0) - (MapState.cz[0] ?? 0) | 0) +
      (ChartNodes.sub_z[i] ?? 0) - (MapState.offset[2] ?? 0)) * 1.18;
    const rx = wx * cy - wz * sy;
    const rz = wx * sy + wz * cy;
    const ry = wy * cp - rz * sp;
    const fz = wy * sp + rz * cp + 11.2 / zoom;
    if (fz < 0.25) continue;
    const ndcX = (rx * focal) / (aspect * fz);
    const ndcY = (ry * focal) / fz;
    const px = (ndcX * 0.5 + 0.5) * rect.width;
    const py = (0.5 - ndcY * 0.5) * rect.height;
    const dist = Math.hypot(px - localX, py - localY);
    if (dist < bestScore) {
      bestScore = dist;
      bestIdx = i;
    }
  }
  return bestIdx;
}

export function instruments(prog: HullProgram) {
  const { Flight, Helm, Bodies, System, MapState } = prog.tables;
  const home = Flight.home[0] ?? 0;
  const target = Flight.target_id[0] ?? home;
  const mode = HULL_LAYOUT.enums.Motion[Helm.mode[0] ?? 0];
  const height = Flight.height[0] ?? 0;
  const altitude = Flight.altitude[0] ?? 0;
  const submerged = (Flight.submerged[0] ?? 0) > 0.5;
  const waterDepth = Flight.water_depth[0] ?? 0;
  const canDive = (Bodies.ocean_flag[home] ?? 0) > 0.5 && (Bodies.lava_flag[home] ?? 0) < 0.5;
  const warp = (Helm.drive[0] ?? 0) > 0;
  const mapOpen = (MapState.open[0] ?? 0) === 1;
  const isStar = home >= 24;
  const targetStar = target >= 24;
  const nearCorona = isStar && height < 0.6 * (Bodies.radius[home] ?? 0);
  const mapLabel = (() => {
    if (!mapOpen) return "";
    const gx = prog.actions.galaxy_cell(MapState.cx[0] ?? 0);
    const gy = prog.actions.galaxy_cell(MapState.cy[0] ?? 0);
    const gz = prog.actions.galaxy_cell(MapState.cz[0] ?? 0);
    const exists = prog.actions.galaxy_exists(gx, gy, gz);
    const kindNames = ["Grand Spiral", "Barred Spiral", "Golden Elliptical", "Starburst Ring", "Flocculent Spiral", "Dwarf Irregular"];
    return exists ? (kindNames[prog.actions.galaxy_kind(gx, gy, gz)] ?? "Galaxy") : "Intergalactic Void";
  })();
  const regime = mapOpen
    ? "Galaxy Map"
    : warp
      ? "Warp"
      : isStar
        ? nearCorona ? "Corona" : "Orbit"
      : submerged
        ? "Underwater"
        : height < 8
          ? "Surface"
          : height < 45
            ? "Atmo"
            : "Orbit";
  const sx = System.sx[0] ?? 0;
  const sy = System.sy[0] ?? 0;
  const sz = System.sz[0] ?? 0;
  const star = systemName(System.star[0] ?? 0, sx, sy, sz);
  const sector = [sx, sy, sz].join(",");
  const query = encodeAddress(sx, sy, sz, home);
  const arrival = mode === "Transfer" ? "In transit" : mode === "Climb" ? "Climbing" : mode === "Descent" ? (isStar ? "Approach" : "Landing") : "";
  const inProgress = mode === "Transfer" || (target === home && arrival !== "");
  const mapCenter = [MapState.cx[0] ?? 0, MapState.cy[0] ?? 0, MapState.cz[0] ?? 0] as const;

  const isMoon = home >= 8 && !isStar;
  const suffix = (id: number) => id >= 16 ? "b" : id >= 8 ? "a" : "";
  const bodyLabel = (id: number) => id >= 24 ? star + " " + "AB"[id - 24] : planetName(star, id);
  const lock = Flight.lock_slot[0] ?? -1;
  const lx = Flight.lock_x[0] ?? 0;
  const ly = Flight.lock_y[0] ?? 0;
  const lz = Flight.lock_z[0] ?? 0;
  const sight = lock === 27
    ? systemName(prog.actions.star_seed(lx, ly, lz), lx, ly, lz)
    : lock >= 0 ? bodyLabel(lock) : "";
  const description = (id: number) => id >= 24
    ? SPECTRAL[[System.spectral, System.spectral2][id - 24]?.[0] ?? 2] ?? "Star"
    : geologyName(Bodies.climate[id] ?? 0, Bodies.key[id] ?? 0);
  const geology = description(home);
  const giant = Bodies.climate[home] === 7;
  const liquid = LIQUIDS[Bodies.liquid[home] ?? 0] ?? "Arid";
  const weather = WEATHER[Bodies.weather_kind[home] ?? 0] ?? "Clear";
  const traits = isMoon ? [geology, "Moon"] : [geology];
  if (Bodies.liquid[home]) traits.push(liquid);
  if (Bodies.life_tier[home] === 1) traits.push("Microbial crust");
  else if (Bodies.flora_kind[home]) traits.push(Bodies.flora_kind[home] === 4 ? "Fungal habitat" : "Land habitat");
  else if (Bodies.has_reef[home]) traits.push("Reef habitat");
  else if (Bodies.has_sky_life[home]) traits.push("Aerial habitat");
  if (Bodies.weather_kind[home]) traits.push(weather);
  if ((Bodies.aurora_strength[home] ?? 0) > 0.2) traits.push("Aurora");
  const starCount = System.star_count[0] ?? 1;
  const starSummary = (SPECTRAL[System.spectral[0] ?? 2] ?? "G-Class") + (starCount >= 2 ? " · Binary" : "");

  return {
    sector,
    query,
    name: bodyLabel(home),
    biome: traits.slice(0, 3).join(" · "),
    starSummary,
    targetName: bodyLabel(target),
    targetBiome: description(target),
    target: targetStar ? String.fromCharCode(65 + target - 24) : String((target & 7) + 1) + suffix(target),
    targetKind: targetStar ? "Star" : target >= 8 ? "Moon" : "Planet",
    moonCount: targetStar ? 0 : Number(Boolean(Bodies.radius[(target & 7) + 8])) + Number(Boolean(Bodies.radius[(target & 7) + 16])),
    count: targetStar ? starCount : System.planet_count[0] ?? 3,
    away: target !== home,
    // A sight lock replaces the HUD text without changing the flight regime.
    flightRegime: regime,
    regime: !mapOpen && !warp && sight ? "→ " + sight : regime,
    mapRegion: mapLabel,
    warp,
    submerged,
    canDive,
    mapOpen,
    lens: MapState.lens[0] ?? 0,
    mapCenter,
    mode,
    tour: Helm.tour[0] === 1,
    altLabel: submerged ? "Depth" : isStar ? "Photosphere" : giant ? "Cloud datum" : "Altitude",
    altitude: submerged ? measure(waterDepth) : measure(giant ? height : Math.max(0, altitude)),
    speed: measure(Math.hypot(Flight.speed[0] ?? 0, Flight.side_speed[0] ?? 0)) + "/s",
    roll: Flight.roll[0] ?? 0,
    inProgress,
    action: inProgress ? arrival : target !== home ? "Fly to" : isStar ? (nearCorona ? "Orbit" : "Skim") : height >= 45 ? (giant ? "Skim" : "Land") : "Orbit",
  };
}

export type Command =
  | "map"
  | "warp"
  | "reset"
  | "scan";

const commands = new Map<string, Command>([
  ["KeyM", "map"],
  ["KeyR", "reset"],
  ["KeyC", "scan"],
]);

export function connectControls(
  prog: HullProgram,
  canvas: HTMLCanvasElement,
  signal: AbortSignal,
  notify: (message: string) => void,
  help: (open?: boolean) => void,
  refreshHud: () => void,
  unlockAudio?: (signal: AbortSignal, tables: HullProgram["tables"]) => void,
) {
  const { Helm, Flight, MapState, ChartNodes } = prog.tables;
  const actions = prog.actions;

  function likeCurrentWorld() {
    const slot = Flight.home[0] ?? -1;
    if (slot < 0 || slot >= 24) return false;
    const scout = scouts.get(prog) ?? createScout();
    scout.like(worldDNA(prog.tables, slot));
    scouts.set(prog, scout);
    ChartNodes.flags[0] = (ChartNodes.flags[0] ?? 0) & 65535;
    return true;
  }

  function getScoutMatch(index = MapState.selected_idx[0] ?? 0) {
    updateScout(prog);
    return Math.max(0, ((ChartNodes.flags[index] ?? 0) >>> 16) - 1) / 254;
  }
  const wakeAudio = () => unlockAudio?.(signal, prog.tables);
  function lockBody(slot: number) {
    wakeAudio();
    actions.lock_body(slot);
    refreshHud();
  }

  const held = new Set<string>();
  const flightKeys = new Set([
    "KeyW", "KeyS", "KeyA", "KeyD",
    "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
    "ShiftLeft", "ShiftRight", "Space",
  ]);
  const options = { signal };
  const pointers = new Map<number, { x: number; y: number; distance: number; pan: boolean }>();
  let lookStickX = 0;
  let lookStickY = 0;
  let touchCruise = false;
  let pinchDist = 0;

  function axes() {
    const keyRight = Number(held.has("KeyD") || held.has("ArrowRight")) - Number(held.has("KeyA") || held.has("ArrowLeft"));
    const keyUp = Number(held.has("KeyW") || held.has("ArrowUp")) - Number(held.has("KeyS") || held.has("ArrowDown"));
    if (MapState.open[0] === 1) {
      MapState.pan[0] = keyRight;
      MapState.pan[1] = 0;
      MapState.pan[2] = -keyUp;
      Helm.thrust[0] = 0;
      Helm.strafe[0] = 0;
      Helm.boost[0] = 0;
      Helm.brake[0] = 0;
      return;
    }
    const boosting = touchCruise || held.has("ShiftLeft") || held.has("ShiftRight");
    Helm.thrust[0] = boosting && keyUp >= 0 ? Math.max(keyUp, 1) : keyUp;
    Helm.strafe[0] = keyRight;
    Helm.boost[0] = Number(boosting);
    Helm.brake[0] = Number(held.has("Space"));
  }

  function setTouchStick(x: number, y: number) {
    wakeAudio();
    const mag = Math.hypot(x, y);
    const deadzone = 0.1;
    if (mag <= deadzone) {
      lookStickX = 0;
      lookStickY = 0;
      return;
    }
    const t = Math.min(1, (mag - deadzone) / (1 - deadzone));
    const shaped = (t * (0.35 + 0.65 * t)) / mag;
    lookStickX = x * shaped;
    lookStickY = y * shaped;
    if (MapState.open[0] !== 1) actions.take_control();
  }

  function setTouchCruise(active: boolean) {
    wakeAudio();
    touchCruise = active;
    if (active && MapState.open[0] !== 1) actions.take_control();
    axes();
  }

  function tick(dt: number) {
    if ((lookStickX === 0 && lookStickY === 0) || MapState.open[0] === 1 || (Helm.drive[0] ?? 0) > 0) return;
    const turnRate = 1.85;
    Helm.pan[0] = (Helm.pan[0] ?? 0) + lookStickX * turnRate * dt;
    Helm.tilt[0] = (Helm.tilt[0] ?? 0) + lookStickY * turnRate * dt;
  }

  const release = () => {
    held.clear();
    lookStickX = 0;
    lookStickY = 0;
    touchCruise = false;
    pinchDist = 0;
    MapState.pan.fill(0);
    MapState.velocity.fill(0);
    pointers.clear();
    axes();
  };

  function visit() {
    release();
    const address = readAddress(location.search);
    if (!address) {
      notify("Invalid address. Returning to origin.");
      actions.visit(0, 0, 0, 0);
      refreshHud();
      return;
    }
    actions.visit(...address);
    if (Flight.home[0] !== address[3]) {
      notify(address[3] >= 24 ? "Companion unavailable. Showing the last star." :
        address[3] >= 8 ? "Moon unavailable. Showing the planet instead." : "Planet out of range. Showing the outermost planet.");
    }
    refreshHud();
  }
  visit();
  window.addEventListener("popstate", visit, options);
  window.addEventListener("blur", release, options);

  function warpTo(sx: number, sy: number, sz: number, slot: number) {
    wakeAudio();
    release();
    if (document.pointerLockElement === canvas) document.exitPointerLock();
    actions.jump_to(sx | 0, sy | 0, sz | 0, slot | 0);
    refreshHud();
  }

  function command(input: Command) {
    wakeAudio();
    if (input === "reset") {
      release();
      actions.visit(0, 0, 0, 0);
    } else if (input === "map") {
      const opening = (MapState.open[0] ?? 0) === 0;
      if (opening && document.pointerLockElement === canvas) document.exitPointerLock();
      actions.set_map_open(opening ? 1 : 0);
      release();
    } else if (input === "scan") {
      if ((MapState.open[0] ?? 0) === 0 && (Helm.drive[0] ?? 0) <= 0) {
        actions.scan_system();
      }
    } else if (input === "warp") {
      if ((MapState.open[0] ?? 0) === 1) {
        const idx = MapState.selected_idx[0] ?? 0;
        if (idx >= 0 && idx < ChartNodes.len) {
          warpTo(ChartNodes.sx[idx] ?? 0, ChartNodes.sy[idx] ?? 0, ChartNodes.sz[idx] ?? 0, 0);
          return;
        }
      }
      actions.jump();
    }
    refreshHud();
  }

  window.addEventListener("keydown", (ev) => {
    if (ev.ctrlKey || ev.altKey || ev.metaKey) return;
    if (ev.target instanceof HTMLInputElement) return;
    if (ev.code === "Tab" && actions.system_pips() !== 0 && !Helm.drive[0]) {
      ev.preventDefault();
      if (!ev.repeat) {
        wakeAudio();
        actions.cycle_in_system_lock();
        refreshHud();
      }
      return;
    }
    if (ev.code === "Space") ev.preventDefault();
    if (ev.repeat) return;
    wakeAudio();
    if (ev.code === "Escape") {
      if ((MapState.open[0] ?? 0) === 1) {
        actions.set_map_open(0);
        release();
        refreshHud();
      } else {
        help(false);
      }
      return;
    }
    if (ev.code === "Slash") {
      help();
      return;
    }
    const chart = MapState.open[0] === 1;
    if (chart && ev.code === "Enter" && !(ev.target instanceof HTMLButtonElement)) {
      ev.preventDefault();
      command("warp");
      return;
    }
    if (flightKeys.has(ev.code)) {
      ev.preventDefault();
      held.add(ev.code);
      if (!chart) actions.take_control();
      axes();
    }
    const action = commands.get(ev.code);
    if (action) {
      ev.preventDefault();
      command(action);
    }
  }, options);

  window.addEventListener("keyup", (ev) => {
    if (held.delete(ev.code)) axes();
  }, options);

  function look(dx: number, dy: number) {
    if ((Helm.drive[0] ?? 0) > 0 || (dx === 0 && dy === 0)) return;
    actions.take_control();
    const sensitivity = 2.0 / Math.max(320, canvas.clientHeight);
    Helm.pan[0] = (Helm.pan[0] ?? 0) + dx * sensitivity;
    Helm.tilt[0] = (Helm.tilt[0] ?? 0) - dy * sensitivity;
  }

  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    if ((MapState.open[0] ?? 0) === 1) {
      const i = MapState.selected_idx[0] ?? 0;
      // Recenter on a selected off-center system when zooming in.
      if (ev.deltaY < 0 && i > 0) {
        actions.populate_chart(ChartNodes.sx[i] ?? 0, ChartNodes.sy[i] ?? 0, ChartNodes.sz[i] ?? 0);
        refreshHud();
      }
      const z = MapState.zoom[0] ?? 1;
      MapState.zoom[0] = Math.max(0.18, Math.min(8, z * Math.exp(-ev.deltaY * 0.0014)));
      return;
    }
    actions.take_control();
    const t = Helm.throttle[0] ?? 0.4;
    Helm.throttle[0] = Math.max(-0.25, Math.min(1.0, t - ev.deltaY * 0.0008));
  }, { signal, passive: false });

  canvas.addEventListener("contextmenu", (ev) => {
    if (MapState.open[0] === 1) ev.preventDefault();
  }, options);

  function twoPointerSpan() {
    if (pointers.size !== 2) return 0;
    const it = pointers.values();
    const a = it.next().value;
    const b = it.next().value;
    return a && b ? Math.hypot(a.x - b.x, a.y - b.y) : 0;
  }

  canvas.addEventListener("pointerdown", (ev) => {
    wakeAudio();
    const chart = MapState.open[0] === 1;
    if (document.pointerLockElement === canvas || ev.button > 2) return;
    // Allow non-primary touch steering while another thumb holds the joystick or Boost.
    if (!chart && (ev.button !== 0 || pointers.size > 0)) return;
    canvas.focus({ preventScroll: true });
    canvas.setPointerCapture(ev.pointerId);
    const pan = chart && (ev.button !== 0 || ev.shiftKey || held.has("Space"));
    pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY, distance: 0, pan });
    if (chart && pointers.size > 1) {
      for (const drag of pointers.values()) drag.pan = true;
      pinchDist = twoPointerSpan();
    }
  }, options);

  canvas.addEventListener("pointermove", (ev) => {
    const chart = MapState.open[0] === 1;
    const drag = pointers.get(ev.pointerId);
    if (!drag) {
      if (chart) MapState.hover_idx[0] = pickChartNode(ev.clientX, ev.clientY, canvas.getBoundingClientRect(), prog.tables);
      return;
    }
    const dx = ev.clientX - drag.x;
    const dy = ev.clientY - drag.y;
    drag.x = ev.clientX;
    drag.y = ev.clientY;
    drag.distance += Math.hypot(dx, dy);
    if (chart) {
      if (pointers.size === 2) {
        const nextDist = twoPointerSpan();
        if (pinchDist > 8 && nextDist > 8) {
          const z = MapState.zoom[0] ?? 1;
          MapState.zoom[0] = Math.max(0.18, Math.min(8, z * (nextDist / pinchDist)));
        }
        pinchDist = nextDist;
      }
      // Each moving finger contributes its share of the centroid delta.
      const height = Math.max(1, canvas.clientHeight) * pointers.size;
      const pan = drag.pan || ev.shiftKey || held.has("Space");
      if (pan || drag.distance > 3) actions.drag_chart(dx / height, dy / height, Number(pan));
    } else if (drag.distance > 3) look(dx, dy);
  }, options);

  canvas.addEventListener("pointerup", async (ev) => {
    const drag = pointers.get(ev.pointerId);
    if (!drag) return;
    const tap = !drag.pan && drag.distance <= 3;
    pointers.delete(ev.pointerId);
    pinchDist = twoPointerSpan();
    if ((MapState.open[0] ?? 0) === 1) {
      if (tap) {
        const rect = canvas.getBoundingClientRect();
        const picked = pickChartNode(ev.clientX, ev.clientY, rect, prog.tables);
        if (picked >= 0) {
          MapState.selected_idx[0] = picked;
          refreshHud();
        } else if (rect.width > 0 && rect.height > 0) {
          const aspect = rect.width / rect.height;
          const ndcX = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
          const ndcY = 1 - ((ev.clientY - rect.top) / rect.height) * 2;
          const tolX = (30 / rect.width) * 2;
          const tolY = (30 / rect.height) * 2;
          if (actions.pick_outer_star(ndcX, ndcY, aspect, tolX, tolY) === 1) {
            refreshHud();
          }
        }
      }
      return;
    }
    if (tap && ev.pointerType === "mouse") {
      try {
        await canvas.requestPointerLock();
      } catch {
        notify("Pointer lock unavailable. Drag to steer.");
      }
    }
  }, options);

  canvas.addEventListener("dblclick", (ev) => {
    if (MapState.open[0] !== 1 || ev.shiftKey || held.has("Space")) return;
    const picked = pickChartNode(ev.clientX, ev.clientY, canvas.getBoundingClientRect(), prog.tables);
    if (picked >= 0 && picked === MapState.selected_idx[0]) command("warp");
  }, options);
  const cancel = (ev: PointerEvent) => {
    pointers.delete(ev.pointerId);
    pinchDist = twoPointerSpan();
  };
  canvas.addEventListener("lostpointercapture", cancel, options);
  canvas.addEventListener("pointercancel", cancel, options);
  document.addEventListener("mousemove", (ev) => {
    if (document.pointerLockElement === canvas && (MapState.open[0] ?? 0) === 0) {
      look(ev.movementX, ev.movementY);
    }
  }, options);
  document.addEventListener("pointerlockchange", () => {
    if (document.pointerLockElement === canvas) notify("360° mouse steering · Esc to release");
  }, options);
  signal.addEventListener("abort", () => {
    release();
    if (document.pointerLockElement === canvas) document.exitPointerLock();
  }, { once: true });

  return { command, warpTo, lockBody, wakeAudio, setTouchStick, setTouchCruise, tick, likeCurrentWorld, getScoutMatch };
}
