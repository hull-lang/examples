// Drive the built ES worker in an actual thread with a separate Dawn
// instance. Exercise the real client, transfers and shutdown acknowledgement.
import assert from "node:assert/strict";
import { Worker as Thread, isMainThread, parentPort, workerData } from "node:worker_threads";
import { readdir, readFile } from "node:fs/promises";

async function workerEnvironment() {
  assert(parentPort);
  const { entry, available } = workerData;
  if (available) {
    const { create, globals } = await import("webgpu");
    Object.assign(globalThis, globals);
    Object.defineProperty(navigator, "gpu", { value: create([]) });
  } else Object.defineProperty(navigator, "gpu", { value: undefined });
  Object.assign(globalThis, {
    addEventListener(name, listener) {
      assert.equal(name, "message");
      parentPort.on("message", data => listener({ data }));
    },
    postMessage(data, { transfer }) {
      parentPort.postMessage(data, transfer);
    },
    async fetch(url) {
      const raw = typeof url === "string" ? url : url.href ?? url.url;
      const assetPath = raw.includes("/assets/") ? raw.slice(raw.indexOf("/assets/")) : raw.replace(/^\.\//, "/");
      assert.match(assetPath, /^\/assets\/step-[\w-]+\.wasm$/);
      const bytes = await readFile("dist" + assetPath);
      return new Response(bytes, { headers: { "Content-Type": "application/wasm" } });
    },
  });
  await import("../dist/assets/" + entry);
}

async function testWorker() {
  const { createServer } = await import("vite");
  const server = await createServer({ server: { middlewareMode: true, hmr: false }, appType: "custom" });
  const entries = (await readdir("dist/assets")).filter(file => /^search\.worker-[\w-]+\.js$/.test(file));
  assert.equal(entries.length, 1);
  const errors = [], closed = Promise.withResolvers();
  let available = false;
  const threads = new Set();
  globalThis.Worker = class {
    constructor(url, { type }) {
      assert.equal(type, "module");
      assert(url.pathname.endsWith("search.worker.ts"));
      this.thread = new Thread(new URL(import.meta.url), { workerData: { entry: entries[0], available } });
      threads.add(this.thread);
      this.thread.on("message", data => {
        if (data.kind === "closed") closed.resolve(data.resources);
        if (data.kind === "error") errors.push(data.reason);
        this.onmessage({ data });
      });
      this.thread.on("error", error => {
        closed.reject(error);
        this.onerror(error);
      });
    }
    postMessage(data, transfer) { this.thread.postMessage(data, transfer); }
    terminate() { void this.thread.terminate(); }
  };
  const fail = reason => errors.push(reason);
  try {
    const { connectWorker } = await server.ssrLoadModule("src/host/search-client.ts");
    const { slab, brain } = await server.ssrLoadModule("src/host/search.ts");
    const { createProgram } = await server.ssrLoadModule("src/sim/step.hull?wasm");
    assert.equal(await connectWorker(fail), undefined, "Missing worker WebGPU must select the local backend");
    available = true;
    const search = await connectWorker(fail);
    assert(search && search.backend === "worker");
    assert.equal(search.width, 1920);
    const live = createProgram();
    try {
      const { actions: a, tables: { Brain, Trial, Lab } } = live;
      a.reset_game(42, 1 / 60);
      a.enable_swarm();
      const transfer = slab(live).slice();
      const stale = search.evaluate(transfer);
      assert.equal(transfer.byteLength, 0);
      search.cancel();
      assert.equal(await stale, undefined, "Cancelled population was delivered");
      a.set_rules(1);
      a.set_materials(1);
      a.set_budget(11000);
      a.enable_swarm();
      for (let i = 0; i < 6; i++) {
        const round = await search.evaluate(i ? undefined : slab(live).slice());
        assert(round && round.count === search.width);
        assert(round.prepareMs > 0 && round.searchMs > round.prepareMs && round.certifyMs > 0);
        assert.equal(round.brain.byteLength, brain(live).byteLength);
        brain(live).set(round.brain);
        a.publish_checkpoint(round.count);
        if (i === 2) {
          assert.equal(Brain.verdict[0], 4);
          assert.equal(Trial.cost[0], Brain.price[0]);
          assert(Trial.cost[0] <= 11000);
        }
      }
      assert.equal(Lab.tested[0], 6 * search.width);
      assert.equal(Lab.edition[0], 3);
      assert(Trial.cost[0] > Brain.price[0]);
      console.log("Built worker", search.tuning, { tested: Lab.tested[0], shown: Trial.cost[0], best: Brain.price[0] });
      const last = search.evaluate();
      search.dispose();
      search.dispose();
      assert.equal(await last, undefined);
      const stats = await closed.promise;
      assert.deepEqual([stats.liveBuffers, stats.liveTextures, stats.msaaStoreViolations], [0, 0, 0]);
      console.log("Dedicated worker teardown", stats);
      assert.deepEqual(errors, []);
    } finally {
      live.dispose();
      search.dispose();
    }
  } finally {
    await Promise.all([...threads].map(thread => thread.terminate()));
    await server.close();
  }
}

if (isMainThread) await testWorker();
else await workerEnvironment();
