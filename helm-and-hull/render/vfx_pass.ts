// Premultiplied-alpha capsule-billboard + procedural rain render pass for `vfx.hull?render`.
// Reads `GpuParticlePool.buffer` directly via typed `ENTRY_BINDINGS`, with transactional init.

import { createRenderBindGroup } from "@hull-lang/sdk";
import type { GpuParticlePool } from "@hull-lang/engine/parts/particles/pool";
import vfxShader, {
  ENTRY_BINDINGS,
  ENTRY_POINTS,
  STRUCT_SIZES,
} from "./vfx.hull?render";

const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const NOMINAL_HEIGHT = 720;
const RAIN_STREAKS = 300;
const EXPECTED_UNIFORM_BYTES = 208;

export interface StormVfxPassOptions {
  readonly device: GPUDevice;
  readonly targetFormat: GPUTextureFormat;
  readonly sampleCount: number;
  readonly pool: GpuParticlePool;
}

export interface StormVfxPass {
  readonly instanceCount: number;
  readonly disposed: boolean;
  uploadUniforms(
    viewProj: Float32Array,
    camBasis: Float32Array,
    camX: number,
    camY: number,
    camZ: number,
    sunX: number,
    sunY: number,
    sunZ: number,
    simTime: number,
    storm: number,
    windAngle: number,
    lightning: number,
    isSrgb: number,
    flashLights: Float32Array,
  ): void;
  draw(pass: GPURenderPassEncoder): void;
  dispose(): void;
}

export async function createStormVfxPass(opts: StormVfxPassOptions): Promise<StormVfxPass> {
  const { device, targetFormat, sampleCount, pool } = opts;

  if (STRUCT_SIZES.VfxUniformsUniform !== EXPECTED_UNIFORM_BYTES) {
    throw new Error(
      `VfxUniformsUniform size mismatch: shader=${STRUCT_SIZES.VfxUniformsUniform}, expected=${EXPECTED_UNIFORM_BYTES}`,
    );
  }

  const owned: GPUBuffer[] = [];
  let uniformBuffer: GPUBuffer;
  let pipeline: GPURenderPipeline;
  let bindGroup: GPUBindGroup;

  try {
    uniformBuffer = device.createBuffer({
      label: "helm-vfx-uniforms",
      size: STRUCT_SIZES.VfxUniformsUniform,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    owned.push(uniformBuffer);

    const module = device.createShaderModule({
      label: "helm-vfx-shader",
      code: vfxShader,
    });

    pipeline = await device.createRenderPipelineAsync({
      label: "helm-vfx-pipeline",
      layout: "auto",
      vertex: { module, entryPoint: ENTRY_POINTS.vs_vfx },
      fragment: {
        module,
        entryPoint: ENTRY_POINTS.fs_vfx,
        targets: [
          {
            format: targetFormat,
            blend: {
              color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-strip", cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: false,
        depthCompare: "less",
      },
      multisample: { count: sampleCount },
    });

    bindGroup = createRenderBindGroup(
      device,
      pipeline,
      ENTRY_BINDINGS.vs_vfx,
      ENTRY_BINDINGS.fs_vfx,
      0,
      {
        _tbl_VfxUniforms: uniformBuffer,
        _tbl_VfxParticles: pool.buffer,
      },
      { label: "helm-vfx-bg" },
    );
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i--) {
      try {
        owned[i]?.destroy();
      } catch {
        // Best-effort transactional rollback
      }
    }
    throw err;
  }

  const uniforms = new Float32Array(STRUCT_SIZES.VfxUniformsUniform / 4);
  let activeInstances = 0;
  let isDisposed = false;

  const uploadUniforms = (
    viewProj: Float32Array,
    camBasis: Float32Array,
    camX: number,
    camY: number,
    camZ: number,
    sunX: number,
    sunY: number,
    sunZ: number,
    simTime: number,
    storm: number,
    windAngle: number,
    lightning: number,
    isSrgb: number,
    flashLights: Float32Array,
  ): void => {
    if (isDisposed) return;

    const m1 = viewProj[1] ?? 0;
    const m5 = viewProj[5] ?? 0;
    const m9 = viewProj[9] ?? 0;
    const focalY = Math.hypot(m1, m5, m9) || 1;
    const storedCount = pool.capacity;

    // VfxUniformsUniform alphabetized std140 layout (208B):
    // cam_pos@0, cam_right@4, cam_up@8, env0@12, flash0..3@16..31, sun_dir@32, view_proj@36
    uniforms[0] = camX;
    uniforms[1] = camY;
    uniforms[2] = camZ;
    uniforms[3] = simTime;

    uniforms[4] = camBasis[0] ?? 1;
    uniforms[5] = camBasis[1] ?? 0;
    uniforms[6] = camBasis[2] ?? 0;
    uniforms[7] = 2 / (focalY * NOMINAL_HEIGHT);

    uniforms[8] = camBasis[3] ?? 0;
    uniforms[9] = camBasis[4] ?? 1;
    uniforms[10] = camBasis[5] ?? 0;
    uniforms[11] = storm;

    uniforms[12] = Math.sin(windAngle);
    uniforms[13] = Math.cos(windAngle);
    uniforms[14] = isSrgb;
    uniforms[15] = storedCount;

    for (let i = 0; i < 16; i++) {
      uniforms[16 + i] = flashLights[i] ?? 0;
    }

    uniforms[32] = sunX;
    uniforms[33] = sunY;
    uniforms[34] = sunZ;
    uniforms[35] = lightning;

    for (let i = 0; i < 16; i++) {
      uniforms[36 + i] = viewProj[i] ?? 0;
    }

    device.queue.writeBuffer(
      uniformBuffer,
      0,
      uniforms.buffer,
      uniforms.byteOffset,
      uniforms.byteLength,
    );
    activeInstances = storedCount + (storm > 0.15 ? RAIN_STREAKS : 0);
  };

  const draw = (pass: GPURenderPassEncoder): void => {
    if (isDisposed || activeInstances === 0) return;
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(4, activeInstances, 0, 0);
  };

  const dispose = (): void => {
    if (isDisposed) return;
    isDisposed = true;
    activeInstances = 0;
    uniformBuffer.destroy();
  };

  return {
    get instanceCount() {
      return activeInstances;
    },
    get disposed() {
      return isDisposed;
    },
    uploadUniforms,
    draw,
    dispose,
  };
}
