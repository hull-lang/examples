// Exercise the real frame graph on ascent, descent and time reversal.
// Use one generated surface as a dense, non-symmetric FFT input.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { openDawn } from "./qa-dawn.mjs";
import { hash32 } from "./train-utils.mjs";

const dawn = await openDawn(1600, 900);
const { device, prog, show, view } = dawn;
const { Flight, Bodies } = prog.tables;
const pass = GPUComputePassEncoder.prototype;
const setPipeline = pass.setPipeline;
const write = device.queue.writeBuffer;
const work = [], uniforms = [];
const n = 256;
const bytes = n * n * 8;
const output = device.createTexture({
  size: [n, n], format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
});
const spectrum = device.createTexture({
  size: [n, n], format: "rgba16float",
  usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
});
const staging = device.createBuffer({ size: 7 * bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
const bands = [0, 2].map(() => device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));

try {
  pass.setPipeline = function (pipeline) {
    if (pipeline.label.startsWith("fft_")) work.push(pipeline.label);
    return setPipeline.call(this, pipeline);
  };
  device.queue.writeBuffer = function (target, offset, data, begin, count) {
    if (target.label.startsWith("ocean ")) uniforms.push(data.slice());
    return write.call(this, target, offset, data, begin, count);
  };
  prog.actions.visit(0, 0, 0, 0);
  for (const [time, height, bands, seeds] of [
    [0, 40, 0, 0], [1, 20, 1, 1], [2, 7, 2, 1], [3, 1, 3, 1],
    [4, 20, 1, 0], [2, 7, 2, 0], [0, 0.25, 3, 0],
  ]) {
    Flight.height[0] = height;
    Flight.time[0] = time;
    work.length = uniforms.length = 0;
    show.frame(view, 0);
    assert.equal(uniforms.length, bands);
    for (const [i, params] of uniforms.entries()) {
      assert.equal(params[0], time);
      assert.equal(params[2], Math.fround([1420, 187.3, 23.1][i]));
      assert.equal(params[7], Bodies.gravity[0]);
    }
    const expected = Array(seeds).fill("fft_seed");
    for (let i = 0; i < bands; i++) expected.push("fft_evolve", "fft_horiz", "fft_vert", "fft_surface");
    if (bands === 3) expected.push("fft_light");
    assert.deepEqual(work, expected);
  }

  const code = readFileSync(new URL("../src/shaders/ocean_fft.wgsl", import.meta.url), "utf8");
  const module = device.createShaderModule({ code });
  const encoder = device.createCommandEncoder();
  const input = show.waveBands[0];
  const copy = (texture, offset) => encoder.copyTextureToBuffer(
    { texture }, { buffer: staging, bytesPerRow: n * 8, offset }, [n, n]);
  copy(input, 0);
  for (const [axis, entryPoint] of ["fft_horiz", "fft_vert"].entries()) {
    const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } });
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 1, resource: input.createView() }, { binding: 2, resource: output.createView() },
    ] });
    const compute = encoder.beginComputePass();
    compute.setPipeline(pipeline);
    compute.setBindGroup(0, group);
    compute.dispatchWorkgroups(n);
    compute.end();
    copy(output, (axis + 1) * bytes);
  }
  // Read back both ends of the spectrum. Disable horizontal displacement
  // for a direct phase comparison against the stored half-precision h0.
  const samples = [uniforms[0].slice(), uniforms[2].slice()];
  for (const [i, params] of samples.entries()) {
    params[0] = 8;
    params[3] = 0;
    device.queue.writeBuffer(bands[i], 0, params);
    for (const entryPoint of ["fft_seed", "fft_evolve"]) {
      const seed = entryPoint === "fft_seed";
      const target = seed ? spectrum : output;
      const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } });
      const entries = [
        { binding: 0, resource: { buffer: bands[i] } }, { binding: 2, resource: target.createView() },
      ];
      if (!seed) entries.push({ binding: 1, resource: spectrum.createView() });
      const compute = encoder.beginComputePass();
      compute.setPipeline(pipeline);
      compute.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
      compute.dispatchWorkgroups(n / 8, n / 8);
      compute.end();
      copy(target, (3 + 2 * i + Number(!seed)) * bytes);
    }
  }
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const data = Float64Array.from(new Uint16Array(staging.getMappedRange()), word => {
    const exponent = (word >> 10) & 31;
    assert(exponent !== 31);
    return (word >> 15 ? -1 : 1) * ((word & 1023) + (exponent ? 1024 : 0)) * 2 ** (Math.max(1, exponent) - 25);
  });
  for (const axis of [0, 1]) {
    let error = 0, power = 0;
    // Direct, unnormalised inverse DFT in double precision, both complex pairs.
    for (const line of [0, 17, 128, 255]) {
      const index = k => 4 * (axis === 0 ? line * n + k : k * n + line);
      for (const pair of [0, 2]) {
        for (let i = 0; i < n; i++) {
          let re = 0, im = 0;
          for (let k = 0; k < n; k++) {
            const angle = 2 * Math.PI * i * k / n;
            const a = data[index(k) + pair], b = data[index(k) + pair + 1];
            re += a * Math.cos(angle) - b * Math.sin(angle);
            im += a * Math.sin(angle) + b * Math.cos(angle);
          }
          const offset = (axis + 1) * n * n * 4 + index(i) + pair;
          error += (data[offset] - re) ** 2 + (data[offset + 1] - im) ** 2;
          power += re ** 2 + im ** 2;
        }
      }
    }
    const relativeRms = Math.sqrt(error / power);
    console.log(axis ? "Columns" : "Rows", { relativeRms });
    assert(relativeRms < 2 ** -10, "FFT error exceeds half-precision resolution");
  }
  for (const [i, params] of samples.entries()) {
    const [time, wind, patch, , , low, high, gravity] = params;
    const seed = new Uint32Array(params.buffer)[4];
    const dk = 2 * Math.PI / patch, bearing = (seed & 1023) * Math.PI / 512;
    const wp = 22 * Math.cbrt(gravity ** 2 / (wind * 140000));
    const alpha = 0.076 * (wind ** 2 / (140000 * gravity)) ** 0.22;
    let error = 0, power = 0, phaseError = 0, phasePower = 0;
    for (let y = -128; y < 128; y++) for (let x = -128; x < 128; x++) {
      const k = Math.hypot(x, y) * dk;
      if (k < low || k >= high) continue;
      const index = 4 * ((x & 255) + n * (y & 255));
      const at = (3 + 2 * i) * n * n * 4 + index;
      const re = data[at], im = data[at + 1];
      const omega = Math.sqrt(gravity * k + 0.0000728 * k ** 3);
      const slope = (gravity + 3 * 0.0000728 * k ** 2) / (2 * omega);
      const sigma = omega <= wp ? 0.07 : 0.09;
      const peak = 3.3 ** Math.exp(-0.5 * ((omega / wp - 1) / sigma) ** 2);
      const sea = alpha * gravity ** 2 / omega ** 5 * Math.exp(-1.25 * (wp / omega) ** 4) * peak;
      const swell = 31.9 * Math.exp(-0.5 * ((k - 0.016) / 0.004) ** 2);
      const focus = Math.exp(-0.5 * ((omega / wp - 1) / 0.65) ** 2);
      const forward = Math.max(0, Math.cos(Math.atan2(y, x) - bearing));
      const spread = (1 - focus) * 0.5857 * forward ** 2 + focus * 0.9371 * forward ** 6 + 0.0127;
      // Box-Muller radius is independent of the random complex phase.
      const hash = hash32((x & 255) ^ ((y & 255) * 65537) ^ Math.imul(seed, 131071));
      const radius = Math.sqrt(-2 * Math.log(Math.max(1e-5, (hash & 0xffffff) / 2 ** 24)));
      const amplitude = 0.5 * radius * dk * Math.sqrt((sea * slope + swell) * spread / k);
      error += (Math.hypot(re, im) - amplitude) ** 2;
      power += amplitude ** 2;
      const c = Math.cos(time * omega), s = Math.sin(time * omega);
      const real = (re + data[at + 2]) * c + (im - data[at + 3]) * s;
      const imag = (im + data[at + 3]) * c + (data[at + 2] - re) * s;
      const result = at + n * n * 4;
      phaseError += (data[result] - real) ** 2 + (data[result + 1] - imag) ** 2;
      phasePower += real ** 2 + imag ** 2;
    }
    const seedRms = Math.sqrt(error / power);
    const phaseRms = Math.sqrt(phaseError / phasePower);
    console.log("Ocean spectrum", { patch, seedRms, phaseRms });
    assert(seedRms < 2 ** -10, "JONSWAP amplitude or directional spreading changed");
    assert(phaseRms < 2 ** -10, "Wrong capillary-gravity phase");
  }
} finally {
  pass.setPipeline = setPipeline;
  device.queue.writeBuffer = write;
  if (staging.mapState === "mapped") staging.unmap();
  staging.destroy();
  for (const buffer of bands) buffer.destroy();
  spectrum.destroy();
  output.destroy();
  const leaks = await dawn.close();
  console.log({ leaks, gpuErrors: dawn.gpuErrors });
  assert.deepEqual(dawn.gpuErrors, []);
  assert.deepEqual([leaks.liveTextures, leaks.liveBuffers, leaks.msaaStoreViolations], [0, 0, 0]);
}
