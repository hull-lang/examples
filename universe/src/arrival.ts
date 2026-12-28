import type { UniverseResources } from "./resources";
import type { HullProgram } from "./sim/main.hull?wasm";

// The visible list is scratch until culling starts. Reuse its first
// kilobytes to send only missing tiles to the bake kernel. A split can
// reassign a slot between any two draws, including after skipped ticks.
const maxBakesPerFrame = 416;

export function createArrival({ device, graph }: UniverseResources, prog: HullProgram) {
  const { tables, tile_ids: ids } = graph.pipelines;
  const { Patches, TileCache, Bodies } = prog.tables;
  // A simulation read can decode new seeds before we draw. Track the
  // last upload independently so a read cannot consume a pending change.
  const seeds = Bodies.bio_seed.slice();
  const baked = new Uint32Array(Patches.cap);
  const order = new Uint32Array(Patches.cap);
  const addresses = new Uint32Array(Patches.cap);
  const pending = new Uint32Array(Patches.cap);
  const arrival = { patchCount: 0, frame: 0, bakes: 0, maxBakesPerFrame, ready: false, cpuMs: 0 };

  function advance(home: number, reset: boolean, local: boolean) {
    const start = performance.now();
    prog.actions.sync_biospheres();
    let biology: "home" | "remote" | undefined;
    for (let i = 0; i < seeds.length; i++) {
      if (seeds[i] === Bodies.bio_seed[i]) continue;
      biology = seeds[home] !== Bodies.bio_seed[home] ? "home" : "remote";
      seeds.set(Bodies.bio_seed);
      break;
    }
    if (reset) {
      arrival.frame = 0;
      arrival.ready = false;
      baked.fill(0);
    }
    arrival.bakes = 0;
    arrival.frame++;
    if (!local && arrival.ready) {
      arrival.cpuMs = performance.now() - start;
      return biology;
    }
    const { slot: slots, front: inView, len: count } = Patches;
    const keys = TileCache.key;
    let changed = reset || arrival.patchCount !== count;
    arrival.patchCount = count;
    let front = 0, rear = count;
    // Bake the lens cone first, then the guard band for mirrors and
    // off-camera shadows. Keep the search table in Morton order.
    for (let i = count - 1; i >= 0; i--) {
      const slot = slots[i];
      if (slot === undefined) throw new Error("Invalid terrain slot");
      const key = keys[slot];
      if (!key) throw new Error("Empty terrain address");
      if (slot !== order[i] || key !== addresses[i]) changed = true;
      order[i] = slot;
      addresses[i] = key;
      if (baked[slot] === key) continue;
      pending[inView[i] ? front++ : --rear] = i;
    }
    if (changed) tables.uploadTable(prog, "Patches");
    const missing = front + count - rear;
    const n = Math.min(maxBakesPerFrame, missing);
    if (n) {
      if (front > n) {
        // Native integer sort, finest level first. The low digit is
        // the patch ID, keeping each level in reverse Morton order.
        const base = Patches.cap;
        const levels = Patches.lod;
        const visible = pending.subarray(0, front);
        for (let i = 0; i < front; i++) {
          const id = visible[i] ?? -1;
          const level = levels[id];
          if (level === undefined) throw new Error("Missing terrain level");
          visible[i] = level * base + id;
        }
        visible.sort().reverse();
        for (let i = 0; i < n; i++) pending[i] = (visible[i] ?? -1) % base;
      }
      if (front < n) pending.copyWithin(front, rear, rear + n - front);
      for (let i = 0; i < n; i++) {
        const slot = order[pending[i] ?? -1];
        if (slot === undefined) throw new Error("Missing terrain address");
        const key = keys[slot];
        if (!key) throw new Error("Empty terrain address");
        baked[slot] = key;
      }
      device.queue.writeBuffer(ids, 0, pending, 0, n);
    }
    arrival.ready = n === missing;
    arrival.bakes = n;
    arrival.cpuMs = performance.now() - start;
    return biology;
  }
  return { arrival, advance };
}
