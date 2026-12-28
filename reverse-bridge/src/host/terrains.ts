import type { HullProgram, LabTableView } from "../sim/step.hull?wasm";

// Piers use grade-relative depths so Reset supports also works on edited spans.
export const terrains = [
  { gap: 26, rise: 1, tons: 1.8, depths: [3.4, 0, 0, 0, 3.4, 0, 0, 0], piers: [] },
  { gap: 30, rise: -5, tons: 1.8, depths: [1.7, 5.6, 0, 0, 0, 0, 0, 0], piers: [] },
  { gap: 38, rise: 3, tons: 4, depths: [5.5, 0, 0, 0, 4.4, 0, 0, 0], piers: [] },
  { gap: 42, rise: 0, tons: 4, depths: [0, 0, 0, 0, 0, 0, 0, 0], piers: [] },
  { gap: 60, rise: 0, tons: 4, depths: [3.4, 0, 0, 0, 3.4, 0, 0, 0], piers: [2.4, 2.4, 2.4] },
  { gap: 70, rise: -3, tons: 4, depths: [3.4, 0, 0, 0, -4.8, 0, 0, 0], piers: [2.4, 2.4] },
] as const;

type Terrain = typeof terrains[number];

function matchesPier(lab: LabTableView, preset: Terrain, i: number) {
  const depth = preset.piers[i];
  if (!depth) return lab.pier_depth[i] === 0;
  const station = (i + 1) / (preset.piers.length + 1);
  return Math.abs((lab.pier_depth[i] ?? 0) - depth) < 0.0001 && Math.abs((lab.pier_t[i] ?? 0) - station) < 0.0001;
}

export function applySupports({ actions, tables }: HullProgram, preset: Terrain) {
  const lab = tables.Lab;
  for (const [i, depth] of preset.depths.entries()) actions.set_pin(i, 0.46, depth);
  // Vacate only changed slots before refitting to avoid collisions or tearing
  // a sound bridge off unchanged bearings when Reset supports is pressed.
  for (let i = 0; i < 3; i++) if (!matchesPier(lab, preset, i)) actions.remove_pillar(i);
  for (const [i, depth] of preset.piers.entries()) {
    if (lab.pier_depth[i]) continue;
    const t = (i + 1) / (preset.piers.length + 1);
    actions.set_pillar(i, (t - 0.5) * (lab.gap[0] ?? 0), t * (lab.rise[0] ?? 0) - depth);
  }
}

export function presetIndex(lab: LabTableView) {
  return terrains.findIndex((preset) =>
    preset.gap === lab.gap[0] && preset.rise === lab.rise[0] && Math.fround(preset.tons) === lab.mass[0]
    && preset.depths.every((d, i) => Math.fround(d) === lab.depth[i] && (!d || lab.inset[i] === Math.fround(0.46)))
    && lab.pier_depth.every((_, i) => matchesPier(lab, preset, i)));
}
