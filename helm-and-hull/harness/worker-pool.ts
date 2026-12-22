// Typed multi-worker pool for parallel Wasm SIMD128 OpenAI-ES pairs and held-out eval batches.

import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { Worker } from "node:worker_threads";
import type {
  EsPairCuriosityResult,
  EsPairGoalResult,
  EsPairSpec,
  WorkerRequest,
  WorkerResponse,
} from "./nn-worker.ts";
import type {
  CuriosityEpisodeResult,
  CuriosityScenario,
  GoalEpisodeResult,
  GoalScenario,
  OpponentKind,
} from "./rollout-shared.ts";

const WORKER_PATH = resolve(dirname(fileURLToPath(import.meta.url)), "nn-worker.ts");

export class NnWorkerPool {
  private readonly workerCount: number;
  private workers: Worker[] = [];
  private jobSeq = 0;

  constructor(workerCount: number) {
    this.workerCount = Math.max(1, workerCount);
  }

  async start(): Promise<void> {
    const readyPromises: Promise<void>[] = [];
    for (let i = 0; i < this.workerCount; i++) {
      const worker = new Worker(WORKER_PATH);
      readyPromises.push(
        new Promise<void>((resolveReady, rejectReady) => {
          const onMsg = (msg: WorkerResponse): void => {
            if (msg.type === "ready") {
              worker.off("message", onMsg);
              worker.off("error", rejectReady);
              resolveReady();
            }
          };
          worker.on("message", onMsg);
          worker.on("error", rejectReady);
        }),
      );
      this.workers.push(worker);
    }
    await Promise.all(readyPromises);
  }

  async evalGoalPairs(
    theta: Float32Array,
    sigma: number,
    scenarios: readonly GoalScenario[],
    pairs: readonly EsPairSpec[],
    selfPlayWeights: Float32Array | null,
  ): Promise<EsPairGoalResult[]> {
    const nW = Math.min(this.workers.length, Math.max(1, pairs.length));
    const chunks: EsPairSpec[][] = Array.from({ length: nW }, () => []);
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (p) chunks[i % nW]?.push(p);
    }
    const settled = await Promise.all(
      chunks.map((chunk, w) => {
        const worker = this.workers[w];
        if (!worker || chunk.length === 0) return Promise.resolve<readonly EsPairGoalResult[]>([]);
        const jobId = ++this.jobSeq;
        return new Promise<readonly EsPairGoalResult[]>((res, rej) => {
          const onMsg = (msg: WorkerResponse): void => {
            if (msg.type === "eval_goal_done" && msg.jobId === jobId) {
              worker.off("message", onMsg);
              worker.off("error", rej);
              res(msg.results);
            }
          };
          worker.on("message", onMsg);
          worker.on("error", rej);
          worker.postMessage({
            type: "eval_goal_pairs",
            jobId,
            theta,
            sigma,
            scenarios,
            pairs: chunk,
            selfPlayWeights,
          } satisfies WorkerRequest);
        });
      }),
    );
    return settled.flat().sort((a, b) => a.pairIndex - b.pairIndex);
  }

  async evalCuriosityPairs(
    theta: Float32Array,
    sigma: number,
    scenarios: readonly CuriosityScenario[],
    pairs: readonly EsPairSpec[],
  ): Promise<EsPairCuriosityResult[]> {
    const nW = Math.min(this.workers.length, Math.max(1, pairs.length));
    const chunks: EsPairSpec[][] = Array.from({ length: nW }, () => []);
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (p) chunks[i % nW]?.push(p);
    }
    const settled = await Promise.all(
      chunks.map((chunk, w) => {
        const worker = this.workers[w];
        if (!worker || chunk.length === 0) return Promise.resolve<readonly EsPairCuriosityResult[]>([]);
        const jobId = ++this.jobSeq;
        return new Promise<readonly EsPairCuriosityResult[]>((res, rej) => {
          const onMsg = (msg: WorkerResponse): void => {
            if (msg.type === "eval_curiosity_done" && msg.jobId === jobId) {
              worker.off("message", onMsg);
              worker.off("error", rej);
              res(msg.results);
            }
          };
          worker.on("message", onMsg);
          worker.on("error", rej);
          worker.postMessage({
            type: "eval_curiosity_pairs",
            jobId,
            theta,
            sigma,
            scenarios,
            pairs: chunk,
          } satisfies WorkerRequest);
        });
      }),
    );
    return settled.flat().sort((a, b) => a.pairIndex - b.pairIndex);
  }

  async evalGoalBatch(
    weights: Float32Array | null,
    scenarios: readonly GoalScenario[],
    candidateBotOverride: OpponentKind | null = null,
  ): Promise<GoalEpisodeResult[]> {
    const nW = Math.min(this.workers.length, Math.max(1, scenarios.length));
    const buckets: { idx: number; sc: GoalScenario }[][] = Array.from({ length: nW }, () => []);
    for (let i = 0; i < scenarios.length; i++) {
      const sc = scenarios[i];
      if (sc) buckets[i % nW]?.push({ idx: i, sc });
    }
    const out: (GoalEpisodeResult | undefined)[] = new Array(scenarios.length);
    await Promise.all(
      buckets.map((bucket, w) => {
        const worker = this.workers[w];
        if (!worker || bucket.length === 0) return Promise.resolve();
        const jobId = ++this.jobSeq;
        return new Promise<void>((res, rej) => {
          const onMsg = (msg: WorkerResponse): void => {
            if (msg.type === "goal_batch_done" && msg.jobId === jobId) {
              worker.off("message", onMsg);
              worker.off("error", rej);
              for (let k = 0; k < bucket.length; k++) {
                const b = bucket[k];
                const r = msg.results[k];
                if (b && r) out[b.idx] = r;
              }
              res();
            }
          };
          worker.on("message", onMsg);
          worker.on("error", rej);
          worker.postMessage({
            type: "eval_goal_batch",
            jobId,
            weights,
            candidateBotOverride,
            scenarios: bucket.map((b) => b.sc),
          } satisfies WorkerRequest);
        });
      }),
    );
    return out.filter((x): x is GoalEpisodeResult => x !== undefined);
  }

  async evalCuriosityBatch(
    weights: Float32Array | null,
    scenarios: readonly CuriosityScenario[],
    candidateBotOverride: OpponentKind | null = null,
  ): Promise<CuriosityEpisodeResult[]> {
    const nW = Math.min(this.workers.length, Math.max(1, scenarios.length));
    const buckets: { idx: number; sc: CuriosityScenario }[][] = Array.from({ length: nW }, () => []);
    for (let i = 0; i < scenarios.length; i++) {
      const sc = scenarios[i];
      if (sc) buckets[i % nW]?.push({ idx: i, sc });
    }
    const out: (CuriosityEpisodeResult | undefined)[] = new Array(scenarios.length);
    await Promise.all(
      buckets.map((bucket, w) => {
        const worker = this.workers[w];
        if (!worker || bucket.length === 0) return Promise.resolve();
        const jobId = ++this.jobSeq;
        return new Promise<void>((res, rej) => {
          const onMsg = (msg: WorkerResponse): void => {
            if (msg.type === "curiosity_batch_done" && msg.jobId === jobId) {
              worker.off("message", onMsg);
              worker.off("error", rej);
              for (let k = 0; k < bucket.length; k++) {
                const b = bucket[k];
                const r = msg.results[k];
                if (b && r) out[b.idx] = r;
              }
              res();
            }
          };
          worker.on("message", onMsg);
          worker.on("error", rej);
          worker.postMessage({
            type: "eval_curiosity_batch",
            jobId,
            weights,
            candidateBotOverride,
            scenarios: bucket.map((b) => b.sc),
          } satisfies WorkerRequest);
        });
      }),
    );
    return out.filter((x): x is CuriosityEpisodeResult => x !== undefined);
  }

  async shutdown(): Promise<void> {
    await Promise.all(
      this.workers.map(
        (worker) =>
          new Promise<void>((res) => {
            worker.once("exit", () => res());
            worker.postMessage({ type: "shutdown" } satisfies WorkerRequest);
          }),
      ),
    );
    this.workers = [];
  }
}
