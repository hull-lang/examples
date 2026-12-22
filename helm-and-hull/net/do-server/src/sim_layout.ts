// Compiled Helm & Hull Wasm sim adapter & slab metadata for Cloudflare Workers / Durable Objects.
// Derived from compiled `games/helm-and-hull/sim.hull` HULL_LAYOUT (zero duplication in protocol.ts).

import type { MatchRoomSim, RoomSimLayout } from "../../backfill";

export const HELM_AND_HULL_SIM_LAYOUT: RoomSimLayout = Object.freeze({
  layoutHash: "2874e368dce8611e",
  buildHash: "816d97b890887208",
  totalBytes: 539824,
  minPages: 10,
  episodeDoneOffset: 320388,
  episodeOutcomeOffset: 320392,
  agentObsOffset: 312168,
  shipsStatusOffset: 325112,
  shipsXOffset: 324408,
  shipsZOffset: 324920,
  shipsYawOffset: 324664,
  shipsSailOffset: 325080,
  shipsPortCdOffset: 322872,
  shipsStbdCdOffset: 323512,
});

interface DoSimExports {
  readonly hull_reset_authoritative?: () => void;
  readonly reset_match_ex?: (seed: number, ship_count: number) => void;
  readonly reset_match?: (seed: number) => void;
  readonly set_input: (slot: number, rudder: number, sail_cmd: number, aim_yaw: number, buttons: number) => void;
  readonly step_tick: () => void;
  readonly hull_slab_hash: () => number;
}

function isDoSimExports(ex: WebAssembly.Exports): ex is WebAssembly.Exports & DoSimExports {
  return (
    (typeof ex.reset_match_ex === "function" || typeof ex.reset_match === "function") &&
    typeof ex.set_input === "function" &&
    typeof ex.step_tick === "function" &&
    typeof ex.hull_slab_hash === "function"
  );
}

/** Instantiates a precompiled `program.wasm` WebAssembly.Module into a MatchRoomSim. */
export function createDoSimAdapter(
  simModule: WebAssembly.Module,
  layout: RoomSimLayout = HELM_AND_HULL_SIM_LAYOUT,
): MatchRoomSim {
  const memory = new WebAssembly.Memory({ initial: layout.minPages });
  const instance = new WebAssembly.Instance(simModule, { env: { memory } });
  if (!isDoSimExports(instance.exports)) {
    throw new Error("Compiled program.wasm is missing required Hull simulation exports");
  }
  const ex = instance.exports;
  let cachedBuf = memory.buffer;
  let view = new DataView(cachedBuf);
  const getView = (): DataView => {
    if (memory.buffer !== cachedBuf) {
      cachedBuf = memory.buffer;
      view = new DataView(cachedBuf);
    }
    return view;
  };

  return {
    memory,
    layout,
    hull_reset_authoritative(): void {
      ex.hull_reset_authoritative?.();
    },
    resetMatch(seed: number, shipCount: number): void {
      ex.hull_reset_authoritative?.();
      if (ex.reset_match_ex) ex.reset_match_ex(seed >>> 0, shipCount | 0);
      else if (ex.reset_match) ex.reset_match(seed >>> 0);
    },
    setInput(slot: number, rudder: number, sailCmd: number, aimYaw: number, buttons: number): void {
      ex.set_input(slot | 0, rudder, sailCmd | 0, aimYaw, buttons >>> 0);
    },
    stepTick(): void {
      ex.step_tick();
    },
    slabHash(): number {
      return ex.hull_slab_hash() >>> 0;
    },
    readEpisodeDone(): boolean {
      return getView().getUint32(layout.episodeDoneOffset, true) !== 0;
    },
    readEpisodeOutcome(): number {
      return getView().getUint32(layout.episodeOutcomeOffset, true) & 0xff;
    },
  };
}
