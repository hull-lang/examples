import assert from "node:assert/strict";
import { createShaderBindGroup } from "@hull-lang/sdk";
import { compileKernels, createArena, createBatches, createLayout } from "../src/host/kernels";
import { createPack } from "../src/host/pack";
import { createProgram } from "../src/sim/step.hull?wasm";
import { BINDINGS, GPU_TABLES } from "../src/sim/swarm.hull?compute";
import { contactFixture, shaftFixture, trucks } from "./test-physics";

// Start an intact, rolling truck at the face of a pier. These off-centre
// starts exercise contact on substep zero without requiring a broken deck.
export async function testConcrete(device: GPUDevice) {
  const { Fleet, Links, Nodes } = GPU_TABLES;
  const kernels = await compileKernels(device, createLayout(device));
  const p = createProgram();
  const { actions, tables: { Trial, Joints, Beams } } = p;
  const pack = createPack(1);
  const arena = createArena(device);
  const { _tbl_Site, _tbl_Plans, _tbl_Fleet, _tbl_Nodes, _tbl_Links } = arena.resources;
  let read: GPUBuffer | undefined;
  try {
    const bind = createShaderBindGroup(device, kernels.test.pipeline, BINDINGS, 0, arena.resources);
    const advance = createBatches(device, arena, pack, kernels);
    read = device.createBuffer({ size: 132, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const error = new Float64Array(16);
    let cases = 0;
    for (const truck of trucks) for (const [kind, ticks] of [
      ["shaft", 1], ["shaft", 11], ["cap", 20], ["panel", 18], ["stock", 1], ["web", 12],
    ] as const) {
      const side = truck.mass > 4 ? -1 : 1;
      const joints = kind === "web" ? [11, 12] : [1, 2];
      if (kind === "web") shaftFixture(p, truck, side);
      else contactFixture(p, truck, kind === "stock" ? "panel" : kind);
      if (kind === "stock") {
        actions.set_materials(7);
        Beams.kind.set([2, 3, 4], 10);
        Beams.gauge.fill(5, 10, 13);
        Beams.a.fill(1, 10, 13);
        Beams.b.fill(2, 10, 13);
        actions.rig_graph();
        assert.equal(Beams.gauge[12], Math.fround(2.4));
      }
      // Pack the fixture as-is. Only the initial velocities and pose differ
      // from a normal dispatch. All later steps use the production kernels.
      pack.prepare({ ...p, actions: { ...actions, propose_graph() {} } });
      pack.upload(device.queue, _tbl_Site, _tbl_Plans, ticks);
      const build = device.createCommandEncoder();
      arena.clear(build);
      const assemble = build.beginComputePass();
      assemble.setPipeline(kernels.build.pipeline);
      assemble.setBindGroup(0, bind);
      assemble.dispatchWorkgroups(1);
      assemble.end();
      device.queue.submit([build.finish()]);
      const pose = () => [Trial.x[0], Trial.y[0], Trial.vx[0], Trial.vy[0]].map(Number);
      device.queue.writeBuffer(_tbl_Fleet, Fleet.columns.truck.relOffset, new Float32Array(pose()));
      if (kind === "web") {
        const v = new Float32Array([-side * 8]);
        for (const z of [8, 24]) device.queue.writeBuffer(_tbl_Nodes, Nodes.columns.pos.relOffset + z, v);
      }
      const encoder = device.createCommandEncoder();
      const roll = encoder.beginComputePass();
      roll.setPipeline(kernels.test.pipeline);
      roll.setBindGroup(0, bind);
      roll.dispatchWorkgroups(1);
      roll.end();
      // Read the very first collision decision, before a spring can fail.
      encoder.copyBufferToBuffer(_tbl_Fleet, Fleet.columns.result.relOffset + 12, read, 128, 4);
      advance(encoder, false, ticks);
      encoder.copyBufferToBuffer(_tbl_Fleet, Fleet.columns.pose.relOffset, read, 0, 16);
      encoder.copyBufferToBuffer(_tbl_Fleet, Fleet.columns.attitude.relOffset, read, 16, 16);
      encoder.copyBufferToBuffer(_tbl_Nodes, Nodes.columns.pos.relOffset, read, 32, 32);
      encoder.copyBufferToBuffer(_tbl_Links, Links.columns.law.relOffset, read, 64, pack.members * 16);
      device.queue.submit([encoder.finish()]);

      actions.evaluate_graph(ticks);
      const expected = [...pose(), Trial.angle[0], Trial.spin[0], Trial.still[0], Trial.sag[0]];
      for (const n of joints) expected.push(Joints.x[n], Joints.y[n], Joints.vx[n], Joints.vy[n]);
      await read.mapAsync(GPUMapMode.READ);
      const actual = new Float32Array(read.getMappedRange()).slice();
      read.unmap();
      for (const [i, v] of expected.entries()) {
        const delta = Math.abs(Number(actual[i]) - Number(v));
        error[i] = Math.max(Number(error[i]), delta);
      }
      const contact = kind === "shaft" || kind === "cap";
      assert.equal(Number(actual[32]) & 7, contact ? 1 : 0, "First substep missed concrete");
      assert.equal(Number(actual[32]) & 7, Trial.drive[0], "GPU/Wasm impact verdict diverged");
      if (kind === "web") {
        assert(Number(actual[8]) * side > 0.99 && Number(actual[8]) * side < 1.2);
        assert(Number(actual[12]) * side > 1.04 && Number(actual[12]) * side < 1.2);
      }
      if (kind === "shaft") assert(Number(actual[2]) < (ticks === 1 ? 3 : -1));
      if (kind === "panel") assert.equal(actual[9], Math.fround(-3 + 0.49));
      if (kind === "stock") {
        assert.equal(pack.members, 4);
        for (const [row, i] of [1, 10, 11, 12].entries()) {
          const offset = 16 + row * 4;
          assert.equal(actual[offset + 2], Beams.tension[i]);
          const laws = [Beams.k[i], Beams.damping[i], Beams.tension[i], Beams.compression[i]];
          for (const [j, law] of laws.entries()) {
            assert(Math.abs(Number(actual[offset + j]) - Number(law)) <= Number(law) * 2e-7);
          }
        }
      }
      cases++;
    }
    const truckDelta = Math.max(...error.subarray(0, 8)), jointDelta = Math.max(...error.subarray(8));
    console.log("GPU/Wasm rolling impacts, rebounds, cap, panels, moving web joints and stock", { cases, truckDelta, jointDelta });
    assert(truckDelta < 0.00001 && jointDelta < 0.0001);
  } finally {
    read?.destroy();
    arena.dispose();
    p.dispose();
  }
}
