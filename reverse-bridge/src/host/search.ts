import { HULL_LAYOUT, type HullProgram } from "../sim/step.hull?wasm";
import { capacity, standardWidth } from "./pack";
import { certify } from "./competition";
import { createSwarm } from "./swarm";

export function slab({ memory }: HullProgram) {
  return new Uint8Array(memory.buffer, 0, HULL_LAYOUT.totalBytes);
}

export function brain({ memory }: HullProgram) {
  const { baseOffset, totalBytes } = HULL_LAYOUT.tables.Brain;
  return new Uint8Array(memory.buffer, baseOffset, totalBytes);
}

export type Round = {
  brain: Uint8Array;
  count: number;
  uploadBytes: number;
  searchMs: number;
  prepareMs: number;
  certifyMs: number;
};

export type Command = { kind: "evaluate"; input?: Uint8Array } | { kind: "cancel" } | { kind: "dispose" };
export type Result =
  | { kind: "ready"; tuning: string; width: number }
  | { kind: "unavailable"; reason: string }
  | { kind: "round"; result: Round | undefined }
  | { kind: "error"; reason: string }
  | { kind: "closed"; resources: { liveBuffers: number; liveTextures: number; msaaStoreViolations: number } };

export type Search = {
  width: number;
  backend: "worker" | "local";
  tuning: string;
  evaluate(input?: Uint8Array): Promise<Round | undefined>;
  cancel(): void;
  dispose(): void;
};

// The worker owns this state. On hosts without worker WebGPU the exact
// same loop borrows the canvas queue and yields between smaller slices.
export async function createSearch(device: GPUDevice, program: HullProgram, shared: boolean): Promise<Search> {
  const swarm = await createSwarm(device, program, { shared, width: shared ? standardWidth : capacity });
  const target = slab(program), output = brain(program);
  const tuning = Object.values(swarm.kernels).map(({ entryPoint, config, stats }) =>
    entryPoint + " " + config.workgroup + "×" + config.items + " " +
    (stats.completed ? stats.timingMode : "incomplete") + " " + stats.evaluations).join(", ");
  let revision = 0, disposed = false;
  return {
    width: swarm.width,
    backend: shared ? "local" : "worker",
    tuning,
    async evaluate(input) {
      const stamp = revision;
      if (input) {
        if (input.byteLength !== target.byteLength) throw Error("Search slab size mismatch");
        target.set(input);
        program.actions.begin_search();
      }
      const batch = await swarm.evaluate(() => !disposed && revision === stamp);
      if (!batch || disposed || revision !== stamp) return;
      const start = performance.now();
      certify(program, batch.width);
      return {
        brain: output.slice(), count: batch.width, uploadBytes: batch.uploadBytes,
        searchMs: batch.ms, prepareMs: batch.prepareMs, certifyMs: performance.now() - start,
      };
    },
    cancel() { revision++; },
    dispose() {
      if (disposed) return;
      disposed = true;
      swarm.dispose();
      program.dispose();
    },
  };
}
