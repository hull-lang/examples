// Pipeline stage write-attribution helpers for Helm & Hull causal experiments.

import type { SlabRuntime } from "@hull-lang/engine/core/host/runtime";
import type { SlabCellDiff } from "@hull-lang/engine/core/host/slab_diff";
import type { SimHullProgram } from "./sim-loader.ts";

const STAGE_ORDER = [
  "core_snapshot_transforms",
  "clock_and_events",
  "stage_decide",
  "stage_sailing",
  "integrate_projectiles",
  "sync_poses_and_colliders",
  "resolve_solid_collisions",
  "sweep_projectiles",
  "stage_contacts",
  "stage_late_camera",
  "stage_pack_agent_obs",
] as const;

const CONTACT_LABELS: Readonly<Record<number, string>> = {
  1: "ship_ram_ship",
  2: "ship_hit_rock",
  3: "ship_hit_boundary",
  4: "projectile_hit_ship",
  5: "projectile_hit_rock",
};

const VFX_LABELS: Readonly<Record<number, string>> = {
  1: "muzzle_flash",
  2: "bow_spray_or_boost",
  3: "wood_splinters",
  4: "water_splash",
  5: "rock_chip",
};

export interface AttributeContext {
  readonly hasContact?: boolean;
  readonly hasShotOrHit?: boolean;
  readonly newValue?: unknown;
}

export function attributeWritePhase(table: string, column: string, ctx: AttributeContext = {}): string {
  if (table === "Transforms" && column.startsWith("prev_")) return "core_snapshot_transforms";
  if (table === "Clock") return column === "freeze_ticks" ? "stage_contacts" : "clock_and_events";
  if (table === "Environment") return "clock_and_events";
  if (table === "AgentObs") return "stage_pack_agent_obs";
  if (table === "Camera") return column === "shake" && ctx.hasShotOrHit ? "stage_decide" : "stage_late_camera";
  if (table === "Contacts") return "resolve_solid_collisions";
  if (table === "RayHit") return "sweep_projectiles";
  if (table === "BuoyancyOut" || table === "FloatBodyOut" || table === "Sails") return "stage_sailing";
  if (table === "HullSections" || table === "Episode") return "stage_contacts";
  if (table === "ShipInputLatch" || table === "Cannons") return "stage_decide";
  if (table === "Match") {
    if (column === "total_shots") return "stage_decide";
    if (column === "wave_slam_count") return "stage_sailing";
    return "stage_contacts";
  }
  if (table === "Ships") {
    if (
      column === "port_cd" || column === "stbd_cd" || column === "brace_timer" ||
      column === "ram_cd" || column === "target_h" || column === "port_cannon" || column === "stbd_cannon"
    ) return "stage_decide";
    if (column === "hp" || column === "breached_count") return "stage_contacts";
    if (column === "status") return ctx.newValue === "Sunk" ? "stage_sailing" : "stage_contacts";
    if (column === "sail") return ctx.newValue === "Torn" && ctx.hasContact ? "stage_contacts" : "stage_decide";
    return "stage_sailing";
  }
  if (table === "Projectiles") {
    if (column === "__len__") return ctx.hasContact ? "stage_contacts" : "stage_decide";
    if (column === "damage" || column === "owner" || column === "owner_slot" || column === "team" || column === "self_handle") {
      return "stage_decide";
    }
    return "integrate_projectiles";
  }
  if (table === "FloatingDebris") return column === "__len__" && ctx.hasContact ? "stage_contacts" : "stage_sailing";
  if (table === "Transforms" || table === "Colliders") return "sync_poses_and_colliders";
  if (table === "VfxSpawns" || table === "SoundEvents") {
    if (ctx.hasContact) return "stage_contacts";
    if (ctx.hasShotOrHit) return "stage_decide";
    return "stage_sailing";
  }
  return "stage_sailing";
}

function readTriggeringContext(rt: SlabRuntime<SimHullProgram>) {
  const prog = rt.program;
  const contacts: { index: number; kind: number; kindLabel: string; a_idx: number; b_idx: number; impulse: number }[] = [];
  for (let i = 0; i < prog.tables.Contacts.len; i++) {
    const kind = prog.tables.Contacts.kind[i] ?? 0;
    contacts.push({
      index: i,
      kind,
      kindLabel: CONTACT_LABELS[kind] ?? `kind_${kind}`,
      a_idx: prog.tables.Contacts.a_idx[i] ?? -1,
      b_idx: prog.tables.Contacts.b_idx[i] ?? -1,
      impulse: Number((prog.tables.Contacts.impulse[i] ?? 0).toFixed(3)),
    });
  }
  const vfx: { index: number; vfx_id: number; label: string; x: number; z: number }[] = [];
  for (let i = 0; i < Math.min(prog.tables.VfxSpawns.len, 16); i++) {
    const id = prog.tables.VfxSpawns.vfx_id[i] ?? 0;
    vfx.push({
      index: i,
      vfx_id: id,
      label: VFX_LABELS[id] ?? `vfx_${id}`,
      x: Number((prog.tables.VfxSpawns.x[i] ?? 0).toFixed(2)),
      z: Number((prog.tables.VfxSpawns.z[i] ?? 0).toFixed(2)),
    });
  }
  const inputs: { slot: number; axis_x: number; axis_y: number; aim_yaw: number; buttons: number }[] = [];
  for (let s = 0; s < Math.min(prog.tables.Input.len, 32); s++) {
    const ax = prog.tables.Input.axis_x[s] ?? 0;
    const ay = prog.tables.Input.axis_y[s] ?? 0;
    const aim = prog.tables.Input.aim_yaw[s] ?? 0;
    const btns = prog.tables.Input.buttons[s] ?? 0;
    if (ax !== 0 || ay !== 0 || btns !== 0) {
      inputs.push({ slot: s, axis_x: Number(ax.toFixed(3)), axis_y: Number(ay.toFixed(3)), aim_yaw: Number(aim.toFixed(3)), buttons: btns });
    }
  }
  return { contacts, vfx, inputs };
}

export function buildCausalAttribution(
  tick: number,
  diffs: readonly SlabCellDiff[],
  baseRt: SlabRuntime<SimHullProgram>,
  variantRt: SlabRuntime<SimHullProgram>,
) {
  const baseCtx = readTriggeringContext(baseRt);
  const varCtx = readTriggeringContext(variantRt);
  const allContacts = [...baseCtx.contacts, ...varCtx.contacts];
  const allVfx = [...baseCtx.vfx, ...varCtx.vfx];
  const hasContact = allContacts.length > 0;
  const hasShotOrHit =
    allVfx.some((v) => v.vfx_id === 1 || v.vfx_id === 3) ||
    diffs.some((d) => d.table === "Projectiles" || d.column === "total_shots");

  const secondaryTables = new Set(["AgentObs", "Transforms", "Colliders", "Camera", "DebugDraws", "BuoyancyOut", "FloatBodyOut", "RayHit"]);
  const annotated = diffs.map((d) => {
    const phase = attributeWritePhase(d.table, d.column, { hasContact, hasShotOrHit, newValue: d.newValue });
    const rank = STAGE_ORDER.findIndex((s) => s === phase);
    return {
      phase,
      phaseRank: rank >= 0 ? rank : STAGE_ORDER.length,
      secondary: secondaryTables.has(d.table) || (d.table === "Clock" && d.column === "rng_state"),
      target: `${d.table}.${d.row}.${d.column}`,
      oldValue: d.oldValue,
      newValue: d.newValue,
    };
  });

  annotated.sort((a, b) => (a.secondary !== b.secondary ? (a.secondary ? 1 : -1) : a.phaseRank - b.phaseRank));
  const primary = annotated[0] ?? null;
  const c0 = allContacts[0];
  const v0 = allVfx[0];
  const i0 = varCtx.inputs[0];
  const triggerText = c0
    ? `Contact[${c0.index}] ${c0.kindLabel}(a=${c0.a_idx},b=${c0.b_idx},imp=${c0.impulse})`
    : v0
      ? `Vfx[${v0.index}] ${v0.label}`
      : i0
        ? `Input[slot=${i0.slot}] axis_x=${i0.axis_x} axis_y=${i0.axis_y} btns=${i0.buttons}`
        : "continuous_integration";

  return {
    phase: primary ? primary.phase : "none",
    target: primary ? primary.target : "none",
    tick,
    summary: primary ? `${primary.phase} -> ${primary.target} @ tick ${tick} (triggered by ${triggerText})` : "no divergence",
    chain: annotated.slice(0, 12).map(({ phase, target, oldValue, newValue }) => ({ phase, target, oldValue, newValue })),
  };
}
