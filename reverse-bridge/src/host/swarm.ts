import { tuneSwarm } from "./tune";
import { GPU_TABLES } from "../sim/swarm.hull?compute";
import { createArena, createLayout, createBatches } from "./kernels";
import { createPack, capacity, standardWidth } from "./pack";
import type { HullProgram } from "../sim/step.hull?wasm";

// Optional sparse physics readback for native parity tests. Rows use
// packed node order. Its transfers count against the same batch limit.
type Sample = { tick: number; rows: readonly { id: number; row: number }[] };

type Options = { shared?: boolean; width?: number };

export async function createSwarm(device: GPUDevice, program: HullProgram, options: Options = {}) {
  const { shared = false, width = standardWidth } = options;
  const pack = createPack(width);
  const result = width <= standardWidth ? GPU_TABLES.Fleet.columns.result : GPU_TABLES.Fleet.columns.outcome;
  const readbackBytes = result.elemSize * width;
  if (readbackBytes >= 16384 || width < 256 || width > capacity || !Number.isInteger(width)
      || capacity * 4 !== program.tables.Brain.scores.length) {
    throw Error("Swarm capacity or result budget exceeded");
  }
  const layout = createLayout(device);
  const kernels = await tuneSwarm(device, layout, program, width);
  const arena = createArena(device);
  const { _tbl_Fleet: fleet, _tbl_Nodes: nodes, _tbl_Site: site, _tbl_Plans: plans } = arena.resources;
  let disposed = false, busy = false;
  let readback: GPUBuffer | undefined;
  function dispose() {
    if (disposed) return;
    disposed = true;
    readback?.destroy();
    arena.dispose();
  }
  try {
    const scores = device.createBuffer({ label: "swarm results", size: readbackBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    readback = scores;
    const encode = createBatches(device, arena, pack, kernels);

    async function prepare(current: () => boolean) {
      if (!shared) {
        pack.prepare(program);
        return;
      }
      let start = performance.now();
      for (let begin = 0; begin < width; begin += 32) {
        pack.prepare(program, begin, Math.min(begin + 32, width));
        if (performance.now() - start > 1000 / 360) {
          await device.queue.onSubmittedWorkDone();
          if (!current() || disposed) return;
          start = performance.now();
        }
      }
    }

    async function submit(first: boolean, frames: number, check: boolean) {
      const encoder = device.createCommandEncoder({ label: "swarm" });
      encode(encoder, first, frames);
      if (check) encoder.copyBufferToBuffer(fleet, GPU_TABLES.Fleet.columns.settled.relOffset, scores, 0, 4);
      device.queue.submit([encoder.finish()]);
      if (!check) {
        if (shared) await device.queue.onSubmittedWorkDone();
        return 0;
      }
      await scores.mapAsync(GPUMapMode.READ, 0, 4);
      if (disposed) return 0;
      try {
        return new Uint32Array(scores.getMappedRange(0, 4))[0] ?? 0;
      } finally {
        scores.unmap();
      }
    }

    async function inspect({ rows }: Sample) {
      const encoder = device.createCommandEncoder({ label: "swarm telemetry" });
      const { Fleet, Nodes } = GPU_TABLES;
      for (const [n, { id, row }] of rows.entries()) {
        const joint = pack.row(id, row);
        encoder.copyBufferToBuffer(fleet, Fleet.columns.pose.relOffset + 16 * id, scores, 48 * n, 16);
        encoder.copyBufferToBuffer(fleet, Fleet.columns.attitude.relOffset + 16 * id, scores, 48 * n + 16, 16);
        encoder.copyBufferToBuffer(nodes, Nodes.columns.pos.relOffset + 16 * joint, scores, 48 * n + 32, 16);
      }
      device.queue.submit([encoder.finish()]);
      const size = 48 * rows.length;
      await scores.mapAsync(GPUMapMode.READ, 0, size);
      try {
        return new Float32Array(scores.getMappedRange(0, size)).slice();
      } finally {
        scores.unmap();
      }
    }

    async function evaluate(current: () => boolean = () => true, sample?: Sample) {
      if (disposed || busy) throw Error("Swarm busy or disposed");
      if (sample && (!Number.isInteger(sample.tick) || sample.tick < 1 || !sample.rows.length
          || sample.rows.length * 48 + readbackBytes >= 16384
          || sample.rows.some(({ id, row }) => !Number.isInteger(id) || id < 0 || id >= width
            || !Number.isInteger(row) || row < 0 || row >= GPU_TABLES.Nodes.capacity / capacity))) {
        throw Error("Invalid swarm sample");
      }
      let state: Float32Array | undefined;
      const started = performance.now();
      busy = true;
      let frames = 0, probes = 0, submissions = 0;
      // Inspect a single completion counter near nominal arrival, then
      // continue only the slow lanes. A missed crossing gets no time cutoff.
      let next = Math.ceil(((program.tables.Lab.gap[0] ?? 0) + 10) * 60 / 7.6);
      try {
        await prepare(current);
        if (disposed || !current()) return;
        const uploadBytes = pack.upload(device.queue, site, plans, sample?.tick);
        const prepared = performance.now();
        // A dedicated device still shares Metal with the canvas. Five
        // frames encode 180 dependent dispatches, enough to keep it busy
        // without a long non-preemptible submit. Pipeline to the next probe.
        let ticks = shared ? 1 : 5;
        // Keep two groups in flight. Wait on the previous group only after
        // submitting the next one, limiting shared GPU queue pressure.
        let fence: Promise<void> | undefined;
        while (current() && !disposed) {
          const limit = sample && !state ? Math.min(next, sample.tick) : next;
          const slice = Math.min(ticks, limit - frames);
          const check = frames + slice >= next;
          if (check && readbackBytes + (probes + 1) * 4 + (sample?.rows.length ?? 0) * 48 >= 16384) {
            throw Error("Swarm readback would exceed 16 KiB");
          }
          frames += slice;
          submissions++;
          const before = performance.now();
          const done = await submit(submissions === 1, slice, check);
          if (!shared && !check && submissions % 4 === 0) {
            const submitted = device.queue.onSubmittedWorkDone();
            if (fence) await fence;
            fence = submitted;
          }
          if (shared) {
            const time = Math.max(0.1, performance.now() - before);
            ticks = Math.max(1, Math.min(24, Math.round(slice * Math.min(1.5, (1000 / 240) / time))));
          }
          if (sample && !disposed && current() && frames === sample.tick) state = await inspect(sample);
          if (!check || disposed || !current()) continue;
          probes++;
          if (done > width) throw Error("Invalid completion count");
          if (done === width) break;
          next = frames + 60 * (1 + Math.floor(probes / 16));
        }
        if (disposed || !current()) return;
        const bytes = readbackBytes + 4 * probes + (state?.byteLength ?? 0);
        const encoder = device.createCommandEncoder({ label: "completed trial scores" });
        encoder.copyBufferToBuffer(fleet, result.relOffset, scores, 0, readbackBytes);
        device.queue.submit([encoder.finish()]);
        await scores.mapAsync(GPUMapMode.READ);
        if (disposed) return;
        try {
          if (!current()) return;
          const records = new Float32Array(scores.getMappedRange());
          if (!records.every(Number.isFinite)) {
            throw Error("Invalid trial scores");
          }
          pack.decode(program, records);
          return { width, frames, submissions, bytes, state, uploadBytes, prepareMs: prepared - started, ms: performance.now() - started };
        } finally {
          scores.unmap();
        }
      } catch (error) {
        if (!disposed) throw error;
      } finally {
        busy = false;
      }
    }

    return { evaluate, dispose, width, kernels };
  } catch (error) {
    dispose();
    throw error;
  }
}
