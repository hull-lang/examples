// Headless Dawn/Metal WebGPU capture & showcase recording stage (fixes P1-10).
// Uses core/host/fixed_step createFixedStepAccumulator so 30fps, 60fps, and 120fps
// captures advance identical wall-clock simulation time (frameIndex / fps).

import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  createFixedStepAccumulator,
  type FixedStepAccumulator,
} from "@hull-lang/engine/core/host/fixed_step";
import {
  createScriptedPolicy,
  loadNnPolicy,
  stepAllAiSlots,
  type CaptainPolicy,
} from "../ai/policy";
import megaBufManifest from "../assets/meshes.megabuf.json";
import { BTN_FIRE_STBD } from "../host/controls";
import { createStormSceneRenderer } from "../render/scene";
import * as simMod from "../sim.hull?wasm";
import type { HullProgram } from "../sim.hull?wasm";

export type StageMode = "duel" | "fleet" | "showcase";

export interface StageContext {
  readonly device: GPUDevice;
  readonly width: number;
  readonly height: number;
  readonly format: GPUTextureFormat;
  readonly fps: number;
}

export interface StageScene {
  step(dt: number, frameIndex: number): void;
  render(
    encoder: GPUCommandEncoder,
    colorView: GPUTextureView,
    width: number,
    height: number,
    frameIndex: number,
  ): void;
  dispose(): void;
}

export interface StageClock {
  readonly fps: number;
  readonly fixedDt: number;
  readonly totalSimTicks: number;
  advanceFrame(dtSec: number, onSimTick: (simTickIndex: number, fixedDt: number) => void): number;
  getAlpha(): number;
  reset(): void;
}

const HERE = dirname(fileURLToPath(import.meta.url));
const ASSETS_DIR = resolve(HERE, "../assets");
const SIM_HZ = 60;
const SHOWCASE_SWITCH_TICK = 360;

/**
 * Deterministic FPS-invariant stage clock backed by `core/host/fixed_step`.
 * Guarantees 30fps, 60fps, and 120fps runs execute identical simulation ticks per second.
 */
export function createStageClock(fps: number, simHz = SIM_HZ): StageClock {
  const safeFps = Number.isFinite(fps) && fps > 0 ? fps : simHz;
  const fallbackDt = 1 / safeFps;
  const maxSubsteps = Math.max(4, Math.ceil(simHz / Math.min(safeFps, simHz)) + 1);
  const accum: FixedStepAccumulator = createFixedStepAccumulator({ hz: simHz, maxSubsteps });
  let totalSimTicks = 0;

  return {
    fps: safeFps,
    fixedDt: accum.fixedDt,
    get totalSimTicks() {
      return totalSimTicks;
    },
    advanceFrame(dtSec: number, onSimTick: (simTickIndex: number, fixedDt: number) => void): number {
      const effectiveDt = Number.isFinite(dtSec) && dtSec > 0 ? dtSec : fallbackDt;
      return accum.step(effectiveDt, (fixedDt) => {
        const tickIdx = totalSimTicks;
        totalSimTicks += 1;
        onSimTick(tickIdx, fixedDt);
      });
    },
    getAlpha: () => accum.getAlpha(),
    reset: () => {
      accum.reset();
      totalSimTicks = 0;
    },
  };
}

function resolveStageMode(raw: string | undefined): StageMode {
  if (raw === "fleet") return "fleet";
  if (raw === "showcase") return "showcase";
  return "duel";
}

function applyDeterministicDuelFire(prog: HullProgram, simTickIndex: number): void {
  if (simTickIndex % 18 !== 4) return;
  const s0 = (prog.tables.Ships.order[0] ?? 0) & 31;
  const yaw = prog.tables.Ships.yaw[s0] ?? 0;
  prog.actions.set_input(0, 0.25, 0, yaw + Math.PI * 0.5, BTN_FIRE_STBD);
}

export async function createScene(ctx: StageContext): Promise<StageScene> {
  const mode = resolveStageMode(process.env.HULL_STAGE_MODE);
  const showDebug = process.env.HULL_STAGE_DEBUG === "1";
  const seed = Number.parseInt(process.env.HULL_STAGE_SEED ?? "42", 10) || 42;
  const shipCount = mode === "fleet" ? 32 : 2;

  const binRaw = readFileSync(resolve(ASSETS_DIR, "meshes.megabuf.bin"));
  const megaBufBytes = new Uint8Array(binRaw.buffer, binRaw.byteOffset, binRaw.byteLength);

  let policy: CaptainPolicy;
  if (mode === "showcase") {
    const nnRaw = readFileSync(resolve(HERE, "../ai/goal_captain.bin"));
    const nnBytes = new Uint8Array(nnRaw.buffer, nnRaw.byteOffset, nnRaw.byteLength);
    policy = await loadNnPolicy(nnBytes);
  } else {
    policy = createScriptedPolicy();
  }

  const prog = await simMod.createProgramStreaming();
  prog.actions.hull_reset_authoritative();
  prog.actions.reset_match_ex(seed, shipCount);

  const renderer = await createStormSceneRenderer({
    device: ctx.device,
    targetFormat: ctx.format,
    width: ctx.width,
    height: ctx.height,
    layout: simMod.HULL_LAYOUT,
    manifest: megaBufManifest,
    megaBufBytes,
  });

  // Pre-advance battle a short fixed burst so frame 0 opens directly into storm combat.
  const preTicks = mode === "showcase" ? 36 : 24;
  for (let pre = 0; pre < preTicks; pre++) {
    stepAllAiSlots(prog, null, policy);
    if (mode !== "showcase" && pre === 18) {
      prog.actions.set_input(0, 0.35, 1, Math.PI * 0.5, BTN_FIRE_STBD);
    }
    prog.actions.step_tick();
    renderer.ingestVfx(prog);
  }

  const clock = createStageClock(ctx.fps, SIM_HZ);
  let lastFrameDt = 1 / Math.max(1, ctx.fps);
  let showcaseSwitched = false;

  const runSingleSimTick = (simTickIndex: number): void => {
    if (mode === "showcase" && !showcaseSwitched && simTickIndex >= SHOWCASE_SWITCH_TICK) {
      showcaseSwitched = true;
      prog.actions.hull_reset_authoritative();
      prog.actions.reset_match_ex(77, 32);
      renderer.resetVfx();
      for (let pre = 0; pre < 18; pre++) {
        stepAllAiSlots(prog, null, policy);
        prog.actions.step_tick();
        renderer.ingestVfx(prog);
      }
    }
    stepAllAiSlots(prog, null, policy);
    if (mode !== "showcase") {
      applyDeterministicDuelFire(prog, simTickIndex);
    }
    prog.actions.step_tick();
    renderer.ingestVfx(prog);
  };

  return {
    step(dt: number, _frameIndex: number) {
      lastFrameDt = Number.isFinite(dt) && dt > 0 ? dt : 1 / Math.max(1, ctx.fps);
      clock.advanceFrame(lastFrameDt, (simTickIndex) => {
        runSingleSimTick(simTickIndex);
      });
    },
    render(_encoder, colorView, width, height) {
      renderer.resize(width, height);
      renderer.render(prog, {
        colorView,
        alpha: clock.getAlpha(),
        dt: lastFrameDt,
        showDebug,
        aim: { activeSide: 1, aimYaw: 0 },
      });
    },
    dispose() {
      policy.dispose();
      renderer.dispose();
      prog.dispose();
    },
  };
}

export default createScene;
