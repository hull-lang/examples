import type { HullProgram } from "../sim/step.hull?wasm";

// Each call advances exactly one simulated second or stops at the first
// terminal tick. A candidate can take as many quanta as it needs.
function runTrial({ tables, actions }: HullProgram, index: number) {
  actions.propose_graph(index);
  do {
    actions.evaluate_graph(60);
  } while ((tables.Trial.drive[0] ?? 0) < 2);
}

// GPU floats are advisory. Only a full, deterministic crossing on exactly
// the nominated graph can replace a certified champion.
export function certify(program: HullProgram, size: number) {
  const { actions, tables: { Brain } } = program;
  const version = Brain.updates[0];
  actions.rank_graphs(size);
  while (Number(Brain.nominee[0]) >= 0) {
    runTrial(program, Number(Brain.nominee[0]));
    actions.confirm_graph(size);
  }
  actions.nominate_rival(size);
  if (Number(Brain.nominee[0]) >= 0) {
    runTrial(program, Number(Brain.nominee[0]));
    actions.store_rival();
  }
  actions.next_round();
  return version !== Brain.updates[0];
}

export function evaluateWasm(program: HullProgram, size: number) {
  if (!Number.isInteger(size) || size < 1 || size * 4 > program.tables.Brain.scores.length) {
    throw Error("Invalid trial population size");
  }
  for (let id = 0; id < size; id++) {
    runTrial(program, id);
    program.actions.record_graph(id);
  }
}
