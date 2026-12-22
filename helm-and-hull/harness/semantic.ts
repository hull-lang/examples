// Schema-safe semantic state extraction and tolerance-aware comparison across layout changes.

import type { SlabRuntime } from "@hull-lang/engine/core/host/runtime";
import type { SimHullProgram } from "./sim-loader.ts";

export interface SemanticSummary {
  readonly clock: { readonly tick: number; readonly sim_time: number; readonly freeze_ticks: number };
  readonly episode: {
    readonly done: number;
    readonly outcome: number;
    readonly winner_team: number;
    readonly progress: number;
    readonly score: number;
    readonly damage_dealt: number;
    readonly damage_taken: number;
  };
  readonly match: {
    readonly state: string;
    readonly ship_count: number;
    readonly total_shots: number;
    readonly broadside_hits: number;
    readonly wave_slam_count: number;
    readonly debris_spawned: number;
  };
  readonly counts: {
    readonly ships: number;
    readonly projectiles: number;
    readonly debris: number;
    readonly obstacles: number;
    readonly contacts: number;
  };
  readonly ships: readonly {
    readonly slot: number;
    readonly team: number;
    readonly status: string;
    readonly sail: string;
    readonly port_cannon: string;
    readonly stbd_cannon: string;
    readonly x: number;
    readonly y: number;
    readonly z: number;
    readonly vx: number;
    readonly vz: number;
    readonly yaw: number;
    readonly heel: number;
    readonly hp: number;
    readonly max_hp: number;
    readonly breached_count: number;
    readonly sections: readonly { readonly kind: number; readonly state: string; readonly hp: number }[];
  }[];
}

export function extractSemanticSummary(rt: SlabRuntime<SimHullProgram>): SemanticSummary {
  const clock = rt.inspectTable("Clock", 1).rows[0]?.cells ?? {};
  const ep = rt.inspectTable("Episode", 1).rows[0]?.cells ?? {};
  const match = rt.inspectTable("Match", 1).rows[0]?.cells ?? {};
  const shipsTbl = rt.inspectTable("Ships", 32);
  const sectionsTbl = rt.inspectTable("HullSections", 256);

  const secByShip = new Map<number, { kind: number; state: string; hp: number }[]>();
  for (const row of sectionsTbl.rows) {
    const sSlot = Number(row.cells["ship_slot"] ?? 0);
    const list = secByShip.get(sSlot) ?? [];
    list.push({
      kind: Number(row.cells["kind"] ?? 0),
      state: String(row.cells["state"] ?? ""),
      hp: Number(row.cells["hp"] ?? 0),
    });
    secByShip.set(sSlot, list);
  }

  return {
    clock: {
      tick: Number(clock["tick"] ?? 0),
      sim_time: Number(clock["sim_time"] ?? 0),
      freeze_ticks: Number(match["freeze_ticks"] ?? 0),
    },
    episode: {
      done: Number(ep["done"] ?? 0),
      outcome: Number(ep["outcome"] ?? 0),
      winner_team: Number(match["winner_team"] ?? 255),
      progress: Number(ep["progress"] ?? 0),
      score: Number(ep["score"] ?? 0),
      damage_dealt: Number(match["damage_dealt"] ?? 0),
      damage_taken: Number(match["damage_taken"] ?? 0),
    },
    match: {
      state: String(match["state"] ?? "Ready"),
      ship_count: Number(match["ship_count"] ?? 0),
      total_shots: Number(match["total_shots"] ?? 0),
      broadside_hits: Number(match["broadside_hits"] ?? 0),
      wave_slam_count: Number(match["wave_slam_count"] ?? 0),
      debris_spawned: Number(match["debris_spawned"] ?? 0),
    },
    counts: {
      ships: shipsTbl.len,
      projectiles: rt.inspectTable("Projectiles", 0).len,
      debris: rt.inspectTable("FloatingDebris", 0).len,
      obstacles: rt.inspectTable("Obstacles", 0).len,
      contacts: rt.inspectTable("Contacts", 0).len,
    },
    ships: shipsTbl.rows.map((row) => ({
      slot: row.slot,
      team: Number(row.cells["team"] ?? 0),
      status: String(row.cells["status"] ?? ""),
      sail: String(row.cells["sail"] ?? ""),
      port_cannon: String(row.cells["port_cannon"] ?? ""),
      stbd_cannon: String(row.cells["stbd_cannon"] ?? ""),
      x: Number(row.cells["x"] ?? 0),
      y: Number(row.cells["y"] ?? 0),
      z: Number(row.cells["z"] ?? 0),
      vx: Number(row.cells["vx"] ?? 0),
      vz: Number(row.cells["vz"] ?? 0),
      yaw: Number(row.cells["yaw"] ?? 0),
      heel: Number(row.cells["heel"] ?? 0),
      hp: Number(row.cells["hp"] ?? 0),
      max_hp: Number(row.cells["max_hp"] ?? 0),
      breached_count: Number(row.cells["breached_count"] ?? 0),
      sections: secByShip.get(row.slot) ?? [],
    })),
  };
}

export function compareSemantic(
  summaryA: unknown,
  summaryB: unknown,
  opts: { readonly floatTolerance?: number } = {},
): {
  readonly match: boolean;
  readonly diffs: readonly { readonly path: string; readonly a: unknown; readonly b: unknown }[];
} {
  const eps = opts.floatTolerance ?? 1e-4;
  const diffs: { path: string; a: unknown; b: unknown }[] = [];

  const visit = (path: string, a: unknown, b: unknown): void => {
    if (a === b) return;
    if (typeof a === "number" && typeof b === "number") {
      if (Number.isNaN(a) && Number.isNaN(b)) return;
      if (Math.abs(a - b) <= eps) return;
      diffs.push({ path, a, b });
      return;
    }
    if (Array.isArray(a) && Array.isArray(b)) {
      const len = Math.max(a.length, b.length);
      for (let i = 0; i < len; i++) visit(`${path}[${i}]`, a[i], b[i]);
      return;
    }
    if (typeof a === "object" && a !== null && typeof b === "object" && b !== null) {
      const recA = Object.fromEntries(Object.entries(a));
      const recB = Object.fromEntries(Object.entries(b));
      const keys = new Set([...Object.keys(recA), ...Object.keys(recB)]);
      for (const k of keys) visit(path ? `${path}.${k}` : k, recA[k], recB[k]);
      return;
    }
    diffs.push({ path, a, b });
  };

  visit("", summaryA, summaryB);
  return { match: diffs.length === 0, diffs };
}
