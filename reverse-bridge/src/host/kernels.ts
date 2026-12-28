import { createShaderBindGroup, specializeComputeWgsl, type GpuTuneConfig } from "@hull-lang/sdk";
import shader, { BINDINGS, GPU_TABLES, STRUCT_SIZES, TUNE_SPACES } from "../sim/swarm.hull?compute";
import type { Pack } from "./pack";

export function createArena(device: GPUDevice) {
  const { STORAGE, COPY_DST, COPY_SRC, UNIFORM } = GPUBufferUsage;
  const owned: GPUBuffer[] = [];
  function dispose() {
    for (const b of owned.splice(0)) b.destroy();
  }
  function buffer(label: string, size: number, usage: number) {
    const b = device.createBuffer({ label, size, usage: usage | COPY_DST });
    owned.push(b);
    return b;
  }
  function storage(table: keyof typeof GPU_TABLES) {
    const { byteLength, capacity } = GPU_TABLES[table];
    const b = buffer(table, byteLength, STORAGE | COPY_SRC);
    device.queue.writeBuffer(b, 0, new Uint32Array([capacity]));
    return b;
  }
  try {
    const resources = {
      _tbl_Site: buffer("Site", STRUCT_SIZES.SiteUniform, UNIFORM),
      _tbl_Plans: storage("Plans"),
      _tbl_Fleet: storage("Fleet"),
      _tbl_Nodes: storage("Nodes"),
      _tbl_Links: storage("Links"),
      _tbl_Failures: storage("Failures"),
    };
    function clear(encoder: GPUCommandEncoder) {
      const { settled } = GPU_TABLES.Fleet.columns;
      const { snapped } = GPU_TABLES.Failures.columns;
      encoder.clearBuffer(resources._tbl_Fleet, settled.relOffset, settled.bytes);
      encoder.clearBuffer(resources._tbl_Failures, snapped.relOffset, snapped.bytes);
    }
    return { resources, clear, dispose };
  } catch (error) {
    dispose();
    throw error;
  }
}

// Share one layout across all the ordered dispatches within a substep.
export function createLayout(device: GPUDevice) {
  const entries: GPUBindGroupLayoutEntry[] = Object.values(BINDINGS).map(({ binding, kind }) => ({
    binding, visibility: GPUShaderStage.COMPUTE,
    buffer: { type: kind === "uniform" ? "uniform"
      : binding === BINDINGS._tbl_Plans.binding ? "read-only-storage" : "storage" },
  }));
  return device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries })] });
}

type Arena = ReturnType<typeof createArena>;
type Kernel = keyof typeof TUNE_SPACES;

export async function compileKernels(device: GPUDevice, layout: GPUPipelineLayout, config?: GpuTuneConfig) {
  const module = device.createShaderModule({ code: shader });
  async function compile(name: Kernel) {
    const space = TUNE_SPACES[name];
    const spec = config ? specializeComputeWgsl(shader, space, config) : undefined;
    const pipeline = await device.createComputePipelineAsync({
      layout, compute: { module: spec ? device.createShaderModule({ code: spec.code }) : module,
        entryPoint: spec?.entryPoint ?? space.entryPoint },
    });
    return { pipeline, workgroupSize: spec?.workgroupSize ?? space.defaultWorkgroup,
      elementsPerInvocation: spec?.elementsPerInvocation ?? 1 };
  }
  const [build, test, pull, move] = await Promise.all([
    compile("assemble"), compile("test_bridges"), compile("pull_links"), compile("move_joints"),
  ]);
  return { build, test, pull, move };
}

export function createBatches(device: GPUDevice, arena: Arena, pack: Pack,
    { build, test, pull, move }: Awaited<ReturnType<typeof compileKernels>>) {
  const group = createShaderBindGroup(device, test.pipeline, BINDINGS, 0, arena.resources);
  function groups(n: number, kernel: typeof test) {
    return Math.ceil(n / (kernel.workgroupSize * kernel.elementsPerInvocation));
  }
  const { width } = pack;
  const trucks = groups(width, test);
  return (encoder: GPUCommandEncoder, first: boolean, frames: number) => {
    const joints = groups(pack.joints, move);
    const links = groups(pack.members, pull);
    if (first) arena.clear(encoder);
    const pass = encoder.beginComputePass();
    pass.setBindGroup(0, group);
    if (first) {
      pass.setPipeline(build.pipeline);
      pass.dispatchWorkgroups(groups(Math.max(width, pack.joints, pack.members), build));
      pass.setPipeline(test.pipeline);
      pass.dispatchWorkgroups(trucks);
    }
    for (let i = 0; i < frames * 12; i++) {
      pass.setPipeline(pull.pipeline);
      pass.dispatchWorkgroups(links);
      pass.setPipeline(move.pipeline);
      pass.dispatchWorkgroups(joints);
      pass.setPipeline(test.pipeline);
      pass.dispatchWorkgroups(trucks);
    }
    pass.end();
  };
}
