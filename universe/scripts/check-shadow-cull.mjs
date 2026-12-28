// Compare the visible, light, water and reflection lists with the
// production shadow map while turning the camera under a fixed sun.
import assert from "node:assert/strict";
import { createShaderBindGroup } from "@hull-lang/sdk";
import { openDawn } from "./qa-dawn.mjs";

const dawn = await openDawn(640, 360);
const { device, prog, engine, show } = dawn;
const { Flight, Patches } = prog.tables;
const owned = [];
function buffer(size, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC) {
  const b = device.createBuffer({ size, usage });
  owned.push(b);
  return b;
}

try {
  const module = device.createShaderModule({ code: engine.scene + `
    @group(0) @binding(18) var<storage, read_write> depths: array<f32>;
    @compute @workgroup_size(8, 8)
    fn qa_depth(@builtin(global_invocation_id) id: vec3u) {
      let xy = id.xy * textureDimensions(shade_map) / 128u;
      depths[id.y * 128u + id.x] = textureLoad(shade_map, xy, 0);
    }` });
  const [cull, depth] = await Promise.all(["cull_tiles", "qa_depth"].map(entryPoint =>
    device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } })));
  const tileDraws = buffer(4 * 20, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
  const tileIds = buffer((4 + 49) * Patches.cap * 4);
  const depths = buffer(128 * 128 * 4);
  const offset = tileDraws.size + tileIds.size;
  const read = buffer(offset + depths.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
  const tiles = createShaderBindGroup(device, cull, engine.SCENE_BINDINGS.cull_tiles, 0, {
    ...show.atmosphere, terrain: show.terrain, patches: show.patches, tile_draws: tileDraws, tile_output: tileIds,
  });
  const sample = device.createBindGroup({
    layout: depth.getBindGroupLayout(0),
    entries: [{ binding: 11, resource: show.shadeMap }, { binding: 18, resource: { buffer: depths } }],
  });

  async function inspect() {
    do { show.frame(dawn.view, 0); } while (!show.arrival.ready);
    assert(show.active.cull);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(cull);
    pass.setBindGroup(0, tiles);
    pass.dispatchWorkgroups(1);
    if (show.active.shadows) {
      pass.setPipeline(depth);
      pass.setBindGroup(0, sample);
      pass.dispatchWorkgroups(16, 16);
    }
    pass.end();
    encoder.copyBufferToBuffer(tileDraws, 0, read, 0, tileDraws.size);
    encoder.copyBufferToBuffer(tileIds, 0, read, tileDraws.size, tileIds.size);
    if (show.active.shadows) encoder.copyBufferToBuffer(depths, 0, read, offset, depths.size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    try {
      const mapped = read.getMappedRange();
      const data = new Uint32Array(mapped);
      const [visible, casters, sea, mirror] = [0, 1, 2, 3].map(i => {
        const count = data[5 * i + 1];
        assert(count <= Patches.len, "Tile list overflow");
        const start = 20 + i * Patches.cap;
        const ids = data.slice(start, start + count);
        assert(ids.every(id => id < Patches.len));
        assert(ids.every((id, j) => j === 0 || ids[j - 1] < id), "Unstable draw order in pass " + i);
        const unique = new Set(ids);
        assert.equal(unique.size, count, "Duplicate tile in pass " + i);
        return unique;
      });
      for (let i = 0; i < Patches.len; i++) {
        const flag = data[20 + 4 * Patches.cap + 49 * i];
        assert.equal(flag, Number(visible.has(i) || sea.has(i)), "Horizon ray cast on wrong receiver");
      }
      const map = show.active.shadows ? new Float32Array(mapped, offset).slice() : undefined;
      assert.equal(casters.size > 0, show.active.shadows);
      return { visible, casters, sea, mirror, map };
    } finally {
      read.unmap();
    }
  }

  const first = await inspect();
  const outside = [...first.casters].filter(id => !first.visible.has(id));
  assert(first.visible.size && outside.length && first.casters.size < Patches.len);
  assert(first.sea.size && first.mirror.size);
  assert(first.map.every(x => x >= 0 && x <= 1));
  const covered = first.map.filter(x => x < 1);
  assert(covered.length && Math.max(...covered) > Math.min(...covered));
  console.log(first.visible.size, "visible,", outside.length, "offscreen casters of", Patches.len, "tiles,", covered.length, "depth samples");

  // Rotate the lens without changing the light basis or the tile set.
  const { forward, right } = Flight;
  const start = forward.slice(), lateral = right.slice();
  const views = new Set();
  for (let i = 0; i < 18; i++) {
    const cos = Math.cos(i * Math.PI / 9), sin = Math.sin(i * Math.PI / 9);
    forward.set(start.map((v, j) => v * cos + lateral[j] * sin));
    right.set(lateral.map((v, j) => v * cos - start[j] * sin));
    const { visible, casters, map } = await inspect();
    assert(visible.size > 0);
    views.add([...visible].join());
    assert.deepEqual(casters, first.casters, "Camera heading changed shadow coverage");
    assert.deepEqual(map, first.map, "Shadow depth changed under a fixed light");
  }
  assert.equal(views.size, 18);
  forward.set(start);
  right.set(lateral);
  for (const height of [8.99, 9, 11.99, 12, 35.99, 36]) {
    Flight.height[0] = height;
    prog.actions.update_patches();
    const { mirror, sea, casters } = await inspect();
    assert.equal(casters.size > 0, height < 12);
    assert.equal(mirror.size > 0, height < 9);
    assert.equal(sea.size > 0, height < 36);
    assert.equal(show.active.reflection, height < 9 || height >= 36);
    console.log({ height, casters: casters.size, mirror: mirror.size, sea: sea.size });
  }
} finally {
  for (const resource of owned) resource.destroy();
  const leaks = await dawn.close();
  console.log("leaks", leaks, "GPU errors", dawn.gpuErrors);
  assert.deepEqual(dawn.gpuErrors, []);
  assert.deepEqual([leaks.liveTextures, leaks.liveBuffers, leaks.msaaStoreViolations], [0, 0, 0]);
}
