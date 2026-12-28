import { createFixedStepAccumulator } from "@hull-lang/engine/core/host/fixed_step";
import { createSlabRuntime } from "@hull-lang/engine/core/host/runtime";
import * as sim from "../sim/step.hull?wasm";
import type { GameRenderer } from "../render/renderer";
import type { Sound } from "./sound";

export const speeds = [1, 2, 4, 8, 16] as const;

export function createClock(
  program: sim.HullProgram, effects: GameRenderer["effects"], sound: Pick<Sound, "hit" | "complete">,
) {
  const runtime = createSlabRuntime(sim, program);
  // Four 60 Hz frames of headroom at the highest rate. Each tick still runs
  // twelve load/force/integration passes and has its own event buffer.
  const fixed = createFixedStepAccumulator({ hz: 60, maxSubsteps: 4 * Math.max(...speeds) });
  const { tables, actions } = program;
  let rate = 1;
  function tick() {
    actions.step_tick();
    const events = tables.VfxSpawns;
    if (events.len) {
      effects.emit(events, 0, rate);
      sound.hit(events, 0, rate);
    }
  }

  return {
    reset: fixed.reset,
    alpha: fixed.getAlpha,
    fixedDt: fixed.fixedDt,
    advance(delta: number, speed: number) {
      if (speed === 0) return 0;
      rate = speed;
      const before = tables.Lab.stage[0];
      // Protect the complete batch with one reusable rollback snapshot.
      const result = runtime.safeStep(() => fixed.step(delta * speed, tick), "step_tick");
      if (!result.ok) throw Error("Wasm trap after tick " + result.trap.tick + ". " + result.trap.message);
      if (before !== 2 && tables.Lab.stage[0] === 2 && (tables.Lab.crossings[0] ?? 0) <= 1) sound.complete();
      return result.value;
    },
  };
}
