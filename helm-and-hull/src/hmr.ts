// Serialized atomic HMR swap controller for Hull Wasm programs (fixes P0-8).
// Drops stale/out-of-order HMR updates via monotonic generation counter, migrates linear
// memory via migrateHullSlab, calls refresh_defs(), and triggers layout-change hooks atomically.

import {
  migrateHullSlab,
  type HullHmrModuleLike,
  type HullHmrProgramLike,
  type HullSlabLayoutLike,
  type HullSlabMigrationResult,
} from "@hull-lang/sdk";

export interface HmrProgramLike extends HullHmrProgramLike {
  readonly actions: { readonly refresh_defs: () => void };
}

export interface HmrSwapResult<
  TProg extends HmrProgramLike = HmrProgramLike,
  TLayout extends HullSlabLayoutLike = HullSlabLayoutLike,
> {
  readonly applied: boolean;
  readonly stale: boolean;
  readonly generation: number;
  readonly program: TProg | null;
  readonly layout: TLayout | null;
  readonly migration: HullSlabMigrationResult | null;
  readonly layoutChanged: boolean;
}

export interface HmrSwapControllerOptions<
  TProg extends HmrProgramLike = HmrProgramLike,
  TLayout extends HullSlabLayoutLike = HullSlabLayoutLike,
> {
  readonly instantiate?: (mod: HullHmrModuleLike<TProg, TLayout>) => TProg | Promise<TProg>;
  readonly onLayoutChanged?: (nextProg: TProg, nextLayout: TLayout, prevLayout: TLayout) => void | Promise<void>;
  readonly onProgramSwapped?: (nextProg: TProg, nextLayout: TLayout) => void;
  readonly onMigrate?: (result: HullSlabMigrationResult, program: TProg, layoutChanged: boolean) => void;
  readonly onError?: (err: unknown) => void;
}

export interface HmrSwapController<
  TProg extends HmrProgramLike = HmrProgramLike,
  TLayout extends HullSlabLayoutLike = HullSlabLayoutLike,
> {
  readonly current: TProg | null;
  readonly layout: TLayout | null;
  readonly generation: number;
  readonly lastMigration: HullSlabMigrationResult | null;
  readonly disposed: boolean;
  swap(mod: HullHmrModuleLike<TProg, TLayout>): Promise<HmrSwapResult<TProg, TLayout>>;
  dispose(): void;
}

export function isHullHmrModule<TProg extends HmrProgramLike, TLayout extends HullSlabLayoutLike>(
  v: unknown,
): v is HullHmrModuleLike<TProg, TLayout> {
  if (typeof v !== "object" || v === null || !("HULL_LAYOUT" in v)) return false;
  const layout = v.HULL_LAYOUT;
  if (typeof layout !== "object" || layout === null || !("totalBytes" in layout) || !("tables" in layout)) {
    return false;
  }
  return (
    ("createProgramStreaming" in v && typeof v.createProgramStreaming === "function") ||
    ("createProgram" in v && typeof v.createProgram === "function")
  );
}

async function defaultInstantiate<TProg extends HmrProgramLike, TLayout extends HullSlabLayoutLike>(
  mod: HullHmrModuleLike<TProg, TLayout>,
): Promise<TProg> {
  if (mod.createProgramStreaming) return await mod.createProgramStreaming();
  if (mod.createProgram) return mod.createProgram();
  throw new Error("HMR module must export createProgramStreaming or createProgram");
}

function layoutsDiffer(prev: HullSlabLayoutLike, next: HullSlabLayoutLike): boolean {
  return prev.layoutHash !== next.layoutHash || prev.totalBytes !== next.totalBytes;
}

export function createHmrSwapController<
  TProg extends HmrProgramLike = HmrProgramLike,
  TLayout extends HullSlabLayoutLike = HullSlabLayoutLike,
>(opts: HmrSwapControllerOptions<TProg, TLayout> = {}): HmrSwapController<TProg, TLayout> {
  let current: TProg | null = null;
  let currentLayout: TLayout | null = null;
  let lastMigration: HullSlabMigrationResult | null = null;
  let latestGen = 0;
  let disposed = false;
  let commitQueue: Promise<void> = Promise.resolve();

  const makeStale = (gen: number): HmrSwapResult<TProg, TLayout> => ({
    applied: false,
    stale: true,
    generation: gen,
    program: current,
    layout: currentLayout,
    migration: null,
    layoutChanged: false,
  });

  const swap = async (mod: HullHmrModuleLike<TProg, TLayout>): Promise<HmrSwapResult<TProg, TLayout>> => {
    if (disposed) throw new Error("HmrSwapController: cannot swap after dispose()");
    latestGen += 1;
    const gen = latestGen;

    let nextProg: TProg;
    try {
      nextProg = opts.instantiate ? await opts.instantiate(mod) : await defaultInstantiate(mod);
    } catch (err) {
      if (gen === latestGen && !disposed) opts.onError?.(err);
      throw err;
    }

    if (disposed || gen !== latestGen) {
      nextProg.dispose();
      return makeStale(gen);
    }

    let result: HmrSwapResult<TProg, TLayout> = makeStale(gen);
    let commitError: unknown = null;
    let hasCommitError = false;

    const runCommit = async (): Promise<void> => {
      if (disposed || gen !== latestGen) {
        nextProg.dispose();
        result = makeStale(gen);
        return;
      }

      const prevProg = current;
      const prevLayout = currentLayout;
      const nextLayout = mod.HULL_LAYOUT;
      let migration: HullSlabMigrationResult | null = null;
      let layoutChanged = false;

      try {
        if (prevProg !== null && prevLayout !== null) {
          migration = migrateHullSlab(
            prevLayout,
            prevProg.memory.buffer,
            nextLayout,
            nextProg.memory.buffer,
          );
          nextProg.actions.refresh_defs();
          layoutChanged = layoutsDiffer(prevLayout, nextLayout);
          if (layoutChanged) await opts.onLayoutChanged?.(nextProg, nextLayout, prevLayout);
          else opts.onProgramSwapped?.(nextProg, nextLayout);
        }
      } catch (err) {
        nextProg.dispose();
        commitError = err;
        hasCommitError = true;
        opts.onError?.(err);
        return;
      }

      if (disposed) {
        nextProg.dispose();
        result = makeStale(gen);
        return;
      }

      current = nextProg;
      currentLayout = nextLayout;
      lastMigration = migration;
      prevProg?.dispose();

      if (migration !== null) opts.onMigrate?.(migration, nextProg, layoutChanged);
      result = {
        applied: true,
        stale: false,
        generation: gen,
        program: nextProg,
        layout: nextLayout,
        migration,
        layoutChanged,
      };
    };

    const nextLink = commitQueue.then(runCommit, runCommit);
    commitQueue = nextLink.then(() => undefined, () => undefined);
    await nextLink;
    if (hasCommitError) throw commitError;
    return result;
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    latestGen += 1;
    const prev = current;
    current = null;
    currentLayout = null;
    prev?.dispose();
  };

  return {
    get current() { return current; },
    get layout() { return currentLayout; },
    get generation() { return latestGen; },
    get lastMigration() { return lastMigration; },
    get disposed() { return disposed; },
    swap,
    dispose,
  };
}
