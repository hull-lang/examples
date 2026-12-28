// Inspect the real arrival textures and scene passes. No captures or film routes.
import assert from "node:assert/strict";
import { globals } from "webgpu";
import { openDawn } from "./qa-dawn.mjs";
import { checkCloudColumns, checkCloudDepth } from "./check-clouds.mjs";
import { checkDescent, checkRockDomain, checkSeaDomain, checkSky } from "./check-gpu.mjs";
import { arrival } from "./qa-routes.mjs";

const tables = [
  ["transmittance", 256, 64, 1],
  ["multiple scattering", 32, 32, 1],
  ["sky view", 192, 108, 1],
  ["aerial perspective", 32, 32, 32],
];
const pigments = "mineral albedo and roughness";
const normals = "mineral normals and occlusion";
const textures = new Map([...tables.map(([name]) => name), pigments, normals].map(name => [name, null]));
const proto = globals.GPUDevice.prototype;
const createTexture = proto.createTexture;
proto.createTexture = function (desc) {
  const texture = createTexture.call(this, desc);
  if (textures.has(desc.label)) textures.set(desc.label, texture);
  return texture;
};

let dawn;
try {
  dawn = await openDawn(1600, 900, { parity: true });
} finally {
  proto.createTexture = createTexture;
}
const { device, engine, prog, show, view } = dawn;

async function read(name, mipLevel = 0) {
  const texture = textures.get(name);
  const width = texture.width >> mipLevel;
  const height = texture.height >> mipLevel;
  const layers = texture.depthOrArrayLayers;
  const row = width * (texture.format === "rgba16float" ? 8 : 4);
  const bytesPerRow = Math.ceil(row / 256) * 256;
  const buffer = device.createBuffer({
    size: bytesPerRow * height * layers, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture, mipLevel }, { buffer, bytesPerRow, rowsPerImage: height }, [width, height, layers]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(buffer.getMappedRange());
    const bytes = Buffer.alloc(row * height * layers);
    for (let y = 0; y < height * layers; y++) {
      bytes.set(src.subarray(y * bytesPerRow, y * bytesPerRow + row), y * row);
    }
    return bytes;
  } finally {
    buffer.destroy();
  }
}

function visit(x, slot) {
  prog.actions.visit(x, 0, 0, slot);
  do { show.frame(view, 0); } while (!show.arrival.ready);
  show.frame(view, 0);
  assert(!show.active.materials && !show.active.optics);
}

try {
  assert.equal(dawn.comparisons.terrain.count, 4_208_640);
  visit(0, 0);
  for (const name of [pigments, normals]) {
    const t = textures.get(name);
    assert.deepEqual([t.format, t.width, t.height, t.depthOrArrayLayers, t.mipLevelCount], ["rgba8unorm", 256, 256, 4, 9]);
  }
  const origin = new Map();
  let normalError = 0;
  for (let mip = 0; mip <= 8; mip++) {
    const a = await read(pigments, mip);
    const n = await read(normals, mip);
    for (let i = 0; i < a.length; i += 4) {
      assert(a[i + 3] >= 22 && n[i + 2] >= 128 && n[i + 3] > 0);
      const length = Math.hypot(n[i] * 2 - 255, n[i + 1] * 2 - 255, n[i + 2] * 2 - 255) / 255;
      normalError = Math.max(normalError, Math.abs(length - 1));
    }
    // Every layer must be populated and distinct even at the last texel.
    const layer = a.length / 4;
    for (let i = 0; i < 4; i++) {
      const data = a.subarray(i * layer, (i + 1) * layer);
      assert(data.some((v, k) => k % 4 !== 3 && v > 0));
      for (let j = 0; j < i; j++) assert(!data.equals(a.subarray(j * layer, (j + 1) * layer)));
    }
    if (!mip) origin.set(pigments, a).set(normals, n);
  }
  assert(normalError <= Math.sqrt(3) / 255, "Non-unit tangent normal");
  for (const [name, w, h, d] of tables) {
    const t = textures.get(name);
    assert.deepEqual([t.format, t.width, t.height, t.depthOrArrayLayers, t.mipLevelCount], ["rgba16float", w, h, d, 1]);
    const data = await read(name);
    origin.set(name, data);
    // Positive binary16 bit patterns sort in value order. Reject infinity,
    // NaN and negative radiance. Transmission cannot grow along a ray.
    const v = new Uint16Array(data.buffer, data.byteOffset, data.byteLength / 2);
    assert(v.every(x => x < 0x7c00), name);
    assert(v.some((x, i) => i % 4 !== 3 && x > 0), name);
    for (let i = 3; i < v.length; i += 4) {
      assert(v[i] <= 0x3c00);
      if (d > 1) assert(i < w * h * 4 ? v[i] === 0x3c00 : v[i] <= v[i - w * h * 4]);
    }
    if (name === "transmittance") {
      assert(v.every(x => x <= 0x3c00));
      for (let c = 0; c < 3; c++) assert(v[c] < v[(w - 1) * 4 + c]);
    }
  }
  await checkRockDomain(device, engine, show.geology);
  await checkSeaDomain(device, engine, prog, show.waveBands);
  visit(0, 11);
  assert(!show.active.sky_view && !show.active.aerial);
  for (const [name] of tables) assert((await read(name)).equals(origin.get(name)), name);
  assert(!(await read(pigments)).equals(origin.get(pigments)));
  visit(-237, 5);
  for (const [name, data] of origin) assert(!(await read(name)).equals(data), name);
  visit(0, 0);
  for (const [name, data] of origin) assert((await read(name)).equals(data), name);
  console.log("4 materials × 9 mips, peak normal error", normalError, "4 LUTs, byte-exact return");
  // Reference straight, tangent and oblique paths by integrating the
  // seeded density profiles at uniform intervals in double precision.
  const b = prog.tables.Bodies;
  let peak = 0, compared = 0;
  for (const [sector, j] of [[0, 0], [0, 1], [0, 2], [0, 3], [-237, 5], [-9180, 0], [3132, 0], [3998, 1], [-3436, 1]]) {
    visit(sector, j);
    assert(show.active.sky_view && show.active.aerial);
    const lut = await read("transmittance");
    const r = b.radius[j], hr = b.air_scale_km[j], hm = b.haze_scale_km[j];
    const top = b.climate[j] === 7 ? 72 : 32;
    for (const y of [0, 4, 10, 20, 30, 40, 52, 61, 63]) {
      const h = top * ((y + 0.5) / 64) ** 2;
      const radius = r + h;
      const edge = -Math.sqrt(h * (r + radius)) / radius;
      for (const x of [0, 1, 4, 10, 20, 40, 60, 80, 100, 130, 163, 195, 224, 255]) {
        const mu = edge + (1 - edge) * ((x + 0.5) / 256) ** 2;
        const offset = radius * mu;
        const path = Math.sqrt(offset ** 2 + (top - h) * (2 * r + top + h)) - offset;
        const ds = path / 2048;
        let gas = 0, haze = 0, ozone = 0;
        for (let k = 0; k < 2048; k++) {
          const d = (k + 0.5) * ds;
          const alt = Math.sqrt(radius ** 2 + d * (d + 2 * offset)) - r;
          gas += Math.exp(-alt / hr) * ds / hr;
          haze += Math.exp(-alt / hm) * ds / hm;
          ozone += Math.max(0, 1 - Math.abs(alt / hr - 2.45) * 0.63) * 0.63 * ds / hr;
        }
        for (let c = 0; c < 3; c++) {
          const tau = gas * b.rayleigh_tau[4 * j + c] + haze * b.aerosol_tau[j] + ozone * b.absorber_tau[4 * j + c];
          const bits = lut.readUInt16LE(8 * (256 * y + x) + 2 * c);
          const e = bits >> 10;
          const value = e ? 2 ** (e - 15) * (1 + (bits & 1023) / 1024) : bits * 2 ** -24;
          peak = Math.max(peak, Math.abs(Math.exp(-tau) - value));
          compared++;
        }
      }
    }
  }
  console.log("Transmittance vs 2048-step reference", { compared, peak });
  assert(peak < 1 / 255);
  await checkCloudColumns(dawn);
  for (const [x, slot, mode] of [[1389, 2, "ringDepth"], [0, 0, "ridge"]]) {
    prog.actions.visit(x, 0, 0, slot);
    arrival(prog, mode);
    if (mode === "ridge") for (let i = 0; i < 60; i++) prog.actions.step(1 / 120);
    do { show.frame(view, 1 / 120); } while (!show.arrival.ready);
    console.log(mode, await checkCloudDepth(dawn));
  }
  // A full refresh after a seek must reproduce the original pixels,
  // even after all Bayer phases and a hard camera cut.
  visit(0, 0);
  assert(show.active.march && !show.active.temporal);
  const start = await dawn.pixels();
  const flight = prog.tables.Flight;
  const time = flight.time[0];
  for (let i = 1; i <= 4; i++) {
    flight.time[0] = time + i / 120;
    show.frame(view, 1 / 120);
    assert(show.active.temporal);
  }
  const forward = flight.forward.slice();
  flight.forward.set(forward.map(x => -x));
  flight.time[0] += 1 / 120;
  show.frame(view, 1 / 120);
  assert(!show.active.temporal);
  flight.forward.set(forward);
  flight.time[0] = time;
  show.frame(view, 0);
  assert(!show.active.temporal);
  assert.equal(Buffer.compare(start, await dawn.pixels()), 0);
  await checkDescent(dawn);
  await checkSky(dawn);
} finally {
  const stats = await dawn.close();
  const leaks = [stats.liveTextures, stats.liveBuffers, stats.msaaStoreViolations];
  console.log("GPU errors", dawn.gpuErrors.length, "leaks", leaks);
  assert.deepEqual(dawn.gpuErrors, []);
  assert.deepEqual(leaks, [0, 0, 0]);
}
