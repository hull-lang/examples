// Probes run on scratch allocations. The shipped graph never maps the
// star catalogue, terrain or particle pool back to the CPU.
import assert from "node:assert/strict";
import { createShaderBindGroup, createTableBuffers, specializeComputeWgsl } from "@hull-lang/sdk";

export async function readBytes(device, encoder, source) {
  const staging = device.createBuffer({
    label: "QA readback", size: source.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    encoder.copyBufferToBuffer(source, 0, staging, 0, source.size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    return staging.getMappedRange().slice(0);
  } finally {
    staging.destroy();
  }
}

// Compare the same eye on both sides of a change of floating origin.
// Include the corner where all three signed lanes wrap at once.
export async function checkSky({ size, prog, show, view, pixels }) {
  const { actions, tables: { Flight, System, Bodies, Helm } } = prog;
  const unit = v => v.map(x => x / Math.hypot(...v));
  async function expose(eye, forward, up) {
    actions.take_control();
    Flight.normal.set(unit(eye));
    Flight.height[0] = Math.hypot(...eye) - Bodies.radius[Flight.home[0]];
    Flight.forward.set(unit(forward));
    Flight.up.set(up);
    Flight.speed[0] = Helm.throttle[0] = 0;
    actions.step(0);
    Flight.lock_slot[0] = -1;
    show.frame(view, 0);
    return pixels();
  }
  const rebases = [];
  for (const [from, delta] of [
    [[0, 0, 0], [1, 0, 0]],
    [[127, 41, -13], [1, 0, 0]],
    [[-128, 127, -128], [-1, 1, -1]],
    [[2147483647, -2147483648, 2147483647], [1, -1, 1]],
  ]) {
    const pair = [];
    for (const side of [0, 1]) {
      const sector = from.map((x, k) => (x + delta[k] * side) | 0);
      actions.visit(...sector, 24);
      const eye = delta.map((d, k) => (d * (0.5 - side) - actions.star_offset(System.star[0], k)) * actions.sector_span(k));
      pair.push(await expose(eye, [1, 0.228, 0.073], [0, 1, 0]));
    }
    let sum = 0, max = 0;
    for (let i = 0; i < pair[0].length; i++) {
      const change = Math.abs(pair[0][i] - pair[1][i]);
      sum += change;
      max = Math.max(max, change);
    }
    const mean = sum / pair[0].length;
    assert(mean < 0.001 && max < 8, "Starfield changed on sector rebase " + from);
    rebases.push({ from, delta, mean, max });
  }

  // The resolved photosphere must take over from the point spread
  // function without losing a white dwarf, pulsar or red giant.
  const approaches = [];
  for (const x of [0, 17, 1]) {
    actions.visit(x, 0, 0, 24);
    const light = [];
    for (const d of [1e9, 1e7, 3e6, 1e6, 6e5, 4e5, 2e5, 1e5, 7e4, 5e4, 3e4, 1e4]) {
      const img = await expose([0, d, 0], [0, -1, 0], [1, 0, 0]);
      let peak = 0;
      for (let y = -2; y < 2; y++) {
        for (let x = -2; x < 2; x++) {
          const k = 4 * (((size.height >> 1) + y) * size.width + (size.width >> 1) + x);
          peak = Math.max(peak, (img[k] + img[k + 1] + img[k + 2]) / 3);
        }
      }
      assert(peak > 120, "Star disappeared at " + d + " km in sector " + x);
      light.push(Math.round(peak));
    }
    approaches.push({ x, radius: Bodies.radius[24], light });
  }
  // Look outward through the back of the companion's Roche lobe. The
  // centre ray would touch the photosphere only *behind* the eye. Its
  // limb must not flash into view as the corona mesh changes winding.
  actions.visit(0, 0, 0, 25);
  const axis = unit([...System.sun2_pos.slice(0, 3)]);
  const side = unit([-axis[2], 0, axis[0]]);
  const [stretch, shift] = System.lobe_b;
  assert.equal(System.spectral2[0], 5);
  const shell = actions.streamer_radius(System.spectral2[0]);
  const outward = axis.map((x, k) => x * stretch * Math.sqrt(shell ** 2 - 1) + side[k]);
  const pair = [];
  for (const r of [shell - 0.00002, shell + 0.00002]) {
    const eye = axis.map(x => x * Bodies.radius[25] * (r * stretch - shift));
    pair.push(await expose(eye, outward, [0, 1, 0]));
    assert.equal(Flight.home[0], 25);
    const distance = (1 + Flight.height[0] / Bodies.radius[25] + shift) / stretch;
    assert(Math.abs(distance - r) < 1e-6);
  }
  let peak = 0, sum = 0;
  for (let i = 0; i < pair[0].length; i++) {
    const change = Math.abs(pair[0][i] - pair[1][i]);
    sum += change;
    peak = Math.max(peak, change);
  }
  const corona = { peak, mean: sum / pair[0].length };
  assert(corona.mean < 0.001 && corona.peak < 8, "Backwards corona " + JSON.stringify(corona));
  console.log("Outward corona crossing", corona);
  // Sweep from a subpixel glint through the handoff to the real globe.
  // Keep the eye off the stellar disc and the inner moon's orbital plane.
  const glints = [];
  actions.visit(1712, 0, 0, 24);
  const planet = Array.from(Bodies.pos.slice(20, 23));
  const dir = unit([planet[0], planet[1] - 65000, planet[2]]);
  for (const km of [500000, 450000, 375000, 300000, 250000, 200000, 150000, 110000, 90000, 75000, 50000, 30000]) {
    actions.visit(1712, 0, 0, 24);
    const img = await expose(planet.map((x, i) => x - dir[i] * km), dir, [0, 1, 0]);
    let peak = 0;
    for (let y = -1; y <= 1; y++) {
      for (let x = -1; x <= 1; x++) {
        const k = 4 * (((size.height >> 1) + y) * size.width + (size.width >> 1) + x);
        peak = Math.max(peak, img[k], img[k + 1], img[k + 2]);
      }
    }
    glints.push({ km, peak });
    assert(peak > 100, "Planet VI disappeared at " + km + " km, peak " + peak);
  }
  // Move less than a thousandth of a pixel across simultaneous XYZ
  // boundaries. Include the tilted dust period and the signed limits.
  const { ChartNodes: nodes, MapState: map } = prog.tables;
  const chart = [];
  actions.visit(0, 0, 0, 0);
  actions.set_map_open(1);
  for (const end of [1, 256, 2048, 2147483648]) {
    const from = [end - 1, -end, end - 1];
    const delta = [1, -1, 1];
    const target = [end | 0, (-end - 1) | 0, (end + 1) | 0];
    actions.populate_chart(...from);
    const selected = nodes.sx.findIndex((x, i) => x === target[0] && nodes.sy[i] === target[1] && nodes.sz[i] === target[2]);
    assert(selected > 0);
    map.selected_idx[0] = selected;
    const epsilon = 2 ** -22;
    actions.move_chart(...delta.map((d, i) => d * (0.5 - epsilon) - map.offset[i]));
    assert.deepEqual([map.cx[0], map.cy[0], map.cz[0]], from);
    show.frame(view, 0);
    const before = await pixels();
    actions.move_chart(...delta.map(d => d * 2 * epsilon));
    assert.deepEqual([map.cx[0], map.cy[0], map.cz[0]], from.map((v, i) => (v + delta[i]) | 0));
    const row = map.selected_idx[0];
    assert.deepEqual([nodes.sx[row], nodes.sy[row], nodes.sz[row]], target);
    show.frame(view, 0);
    const after = await pixels();
    let sum = 0, max = 0;
    for (let i = 0; i < before.length; i++) {
      const change = Math.abs(after[i] - before[i]);
      sum += change;
      max = Math.max(max, change);
    }
    const mean = sum / before.length;
    assert(mean < 0.002 && max < 8, "Galaxy changed on chart rebase " + from);
    chart.push({ from, target, mean, max });
  }
  actions.set_map_open(0);
  console.log("Starfield rebases and approaches", rebases, approaches, chart);
  console.log("Planet glint to globe", glints);
  return { rebases, approaches, chart, glints, corona };
}

// Sample the adjacent representable altitudes, with the clock frozen.
// These thresholds switch terrain pipelines, per-pixel height and clouds.
export async function checkDescent({ prog, show, view, pixels }) {
  const { actions, tables: { Flight, Helm } } = prog;
  const crossings = [];
  const worlds = [[0, 0, 0, 0], [-136, 131, 57, 1], [-17, 10, -7, 0], [-1, -1, 0, 0], [32, -1, -7, 0], [0, 0, 0, 11], [0, 0, 0, 3]];
  for (const address of worlds) {
    actions.visit(...address);
    actions.take_control();
    do { show.frame(view, 0); } while (!show.arrival.ready);
    Flight.forward.set(Flight.normal.slice(0, 3).map(x => -x));
    Flight.up.set(Flight.tangent.slice(0, 3));
    Helm.throttle[0] = Flight.speed[0] = 0;
    Flight.time[0] = 1;
    for (const height of [3.5, actions.cloud_base_km(), 8, 11.5, 12, 18, 23, 28, 36, 48, 64, 72, 156, 185, 210, 245]) {
      if (address[3] >= 8 && height > 5.5 * prog.tables.Bodies.radius[address[3]]) continue;
      Flight.height[0] = height;
      actions.step(0);
      assert.equal(Flight.home[0], address[3]);
      assert.equal(Flight.height[0], height);
      const value = new Float32Array([height]);
      const bits = new Uint32Array(value.buffer);
      bits[0]--;
      Flight.height[0] = value[0];
      show.frame(view, 0);
      const before = await pixels();
      bits[0] += 2;
      Flight.height[0] = value[0];
      show.frame(view, 0);
      const after = await pixels();
      let sum = 0, changed = 0;
      for (let i = 0; i < before.length; i++) {
        if ((i & 3) === 3) continue;
        const diff = Math.abs(before[i] - after[i]);
        sum += diff;
        if (diff > 8) changed++;
      }
      const channels = before.length * 0.75;
      const mean = sum / channels;
      // Silhouette samples can flip. A material or coastline must not.
      assert(mean < 0.1 && changed < 0.001 * channels, `Discontinuous descent at ${height} km on ${address}, mean ${mean}, changed ${changed}/${channels}`);
      crossings.push({ address, height, mean, changed });
    }
  }
  console.log("Descent boundaries", crossings.length, "peak mean change", Math.max(...crossings.map(x => x.mean)));
  return crossings;
}

// The first rows exercise the complete reflection and refraction domain.
// The last row isolates the shared projection axis where XY and YZ both
// collapse to lines and can leave a grid even on a non-periodic sea.
export async function checkSeaDomain(device, engine, prog, bands) {
  const lags = [0, 23.1, 27.3, 187.3, 220, 1420, 2840, 4260, 5680];
  const samples = 8192;
  const code = engine.scene + `
    @group(0) @binding(18) var<storage, read_write> water: array<vec4f>;
    @compute @workgroup_size(64)
    fn qa_ocean(@builtin(global_invocation_id) id: vec3u) {
      let offsets = array<f32, ${lags.length}>(${lags.map(m => (m / 1000).toFixed(4))});
      let x = f32(id.x % 128u) * 0.046875 - 3.0;
      let z = f32(id.x / 128u) * 0.09375 - 3.0;
      if (id.y == ${lags.length}u) {
        let p = AX * x + AY * 236.59 + AZ * z;
        let g = sample_fft_cascade(p, vec3f(0.0), AY, 0.1873, 0.0, ocean_c1).grad;
        let dx = sample_fft_cascade(p + AX * 0.0008, vec3f(0.0), AY, 0.1873, 0.0, ocean_c1).grad - g;
        let dz = sample_fft_cascade(p + AZ * 0.0008, vec3f(0.0), AY, 0.1873, 0.0, ocean_c1).grad - g;
        water[id.y * ${samples}u + id.x] = vec4f(dot(dx, AX), dot(dx, AZ), dot(dz, AX), dot(dz, AZ));
        return;
      }
      let p = vec3f(x + offsets[id.y], 0, z);
      let origin = vec3f(0, 236.59, 0);
      let wave = waves(p + sea_drift(p + origin), origin, vec3f(0, 1, 0), 0.00018);
      water[id.y * ${samples}u + id.x] = vec4f(wave.dy, wave.grad.xz, wave.foam);
    }`;
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "qa_ocean" },
  });
  const tables = createTableBuffers(device, engine.HULL_LAYOUT, ["Flight"]);
  const output = device.createBuffer({ size: (lags.length + 1) * samples * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  try {
    tables.uploadTable(prog, "Flight");
    const sampler = device.createSampler({
      addressModeU: "repeat", addressModeV: "repeat", minFilter: "linear", magFilter: "linear", mipmapFilter: "linear",
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: tables.buffers.Flight } },
        { binding: 9, resource: sampler },
        { binding: 14, resource: bands[0].createView() },
        { binding: 15, resource: bands[1].createView() },
        { binding: 20, resource: bands[2].createView() },
        { binding: 18, resource: { buffer: output } },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(samples / 64, lags.length + 1);
    pass.end();
    const water = new Float32Array(await readBytes(device, encoder, output));
    assert(water.every(Number.isFinite));
    const correlation = lags.slice(1).map((metres, k) => {
      let dot = 0, energyA = 0, energyB = 0, squared = 0;
      for (let i = 0; i < samples; i++) {
        const a = 4 * i, b = a + 4 * (k + 1) * samples;
        squared += (water[a] - water[b]) ** 2;
        for (const axis of [1, 2]) {
          dot += water[a + axis] * water[b + axis];
          energyA += water[a + axis] ** 2;
          energyB += water[b + axis] ** 2;
        }
      }
      const gradient = dot / Math.sqrt(energyA * energyB);
      const heightDeltaRms = Math.sqrt(squared / samples);
      assert(Math.abs(gradient) < 0.8 && heightDeltaRms > 0.1, "Repeated ocean at " + metres + " m");
      return { metres, gradient, heightDeltaRms };
    });
    let aligned = 0, transverse = 0;
    for (let i = lags.length * samples * 4; i < water.length; i += 4) {
      aligned += water[i] ** 2 + water[i + 3] ** 2;
      transverse += water[i + 1] ** 2 + water[i + 2] ** 2;
    }
    const crossSlope = transverse / (aligned + transverse);
    assert(crossSlope > 0.1, "Sea collapsed into two perpendicular waves at the common projection axis");
    console.log("Ocean gradient correlations", correlation.map(r => [r.metres, r.gradient.toFixed(3)]), { crossSlope });
    return { samples, correlation, crossSlope };
  } finally {
    output.destroy();
    tables.destroy();
  }
}

// Try the actual atlas periods as well as offsets from 1 m to 100 km.
// A cliff facing the common axis of the first two projections needs
// detail along both tangent directions, even at a grazing angle.
export async function checkRockDomain(device, engine, { pbr_albedo_rough, pbr_normal_ao, wrap_smp }) {
  const cases = 4 * 5; // Two axes, two cliff normals, four layers and their blend.
  const offsets = [0, 0.001, 0.03125 / 1.96, 0.03125, 0.04, 0.125 / 1.96, 0.125, 1 / 4.26, 1 / (1.34 * 1.618033989), 1 / 1.34, 1, 2, 4, 10, 100];
  const samples = 8192;
  const code = engine.scene + `
    @group(0) @binding(18) var<storage, read_write> rock_probes: array<vec2f>;
    @compute @workgroup_size(64)
    fn qa_rock(@builtin(global_invocation_id) id: vec3u) {
      let offsets = array<f32, ${offsets.length}>(${offsets.map(x => x.toFixed(9))});
      let x = f32(id.x % 128u) * 0.0473 - 3.0;
      let z = f32(id.x / 128u) * 0.0919 - 3.0;
      let axis = select(AX, AZ, (id.z & 2u) != 0u);
      let n = select(AY, normalize(AX * 0.63 + AY * 0.67 + AZ * 0.39), (id.z & 1u) != 0u);
      let p = x * AX + 249.82 * AY + z * AZ + offsets[id.y] * axis;
      var weights = vec4f(0.25);
      if (id.z < 16u) {
        weights = vec4f(0);
        weights[id.z / 4u] = 1.0;
      }
      let g = mineral(p, n, 0.36, weights).grad;
      rock_probes[(id.z * ${offsets.length}u + id.y) * ${samples}u + id.x] = vec2f(dot(g, AX), dot(g, AZ));
    }`;
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "qa_rock" },
  });
  const output = device.createBuffer({
    size: cases * offsets.length * samples * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  try {
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 8, resource: pbr_albedo_rough }, { binding: 9, resource: wrap_smp },
        { binding: 10, resource: pbr_normal_ao },
        { binding: 18, resource: { buffer: output } },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(samples / 64, offsets.length, cases);
    pass.end();
    const slopes = new Float32Array(await readBytes(device, encoder, output));
    assert(slopes.every(Number.isFinite));
    const correlation = offsets.slice(1).map((km, i) => {
      let worst = 0;
      for (let k = 0; k < cases; k++) {
        const start = k * offsets.length * samples * 2;
        let dot = 0, energyA = 0, energyB = 0;
        for (let j = start; j < start + 2 * samples; j++) {
          const a = slopes[j], b = slopes[j + (i + 1) * 2 * samples];
          dot += a * b;
          energyA += a * a;
          energyB += b * b;
        }
        worst = Math.max(worst, Math.abs(dot) / Math.sqrt(energyA * energyB));
      }
      assert(worst < 0.8, "Repeated rock at " + km * 1000 + " m");
      return { metres: km * 1000, worst };
    });
    console.log("Rock gradient correlations", correlation.map(r => [r.metres, r.worst.toFixed(3)]));
    return { samples, correlation };
  } finally {
    output.destroy();
  }
}

async function terrain(device, engine, prog) {
  // Append a compute entry to the actual render shader, including Hull's
  // emitted planet_height function. Inputs are the same f32 values on both backends.
  // Split the dispatch across rows. Four million probes exceed WebGPU's
  // 65,535-workgroup limit along a single dimension.
  const row = 32768;
  const direct = 12 * 512;
  const code = engine.scene + `
    struct Probe { n: vec3f, key: u32 }
    @group(0) @binding(18) var<storage, read> probes: array<Probe>;
    @group(0) @binding(19) var<storage, read_write> heights: array<vec2f>;
    @group(0) @binding(42) var<storage, read> profiles: array<array<f32, 8>>;
    @compute @workgroup_size(64)
    fn qa_height(@builtin(global_invocation_id) id: vec3u) {
      let i = id.y * ${row}u + id.x;
      if (i >= arrayLength(&probes)) { return; }
      let p = probes[i];
      let start = arrayLength(&probes) - ${direct}u;
      var h: f32;
      if (i >= start) {
        let j = (i - start) % 12u;
        h = surface_height(j + 2u * (j / 6u), p.n);
      } else {
        let m = profiles[i % arrayLength(&profiles)];
        h = planet_height(p.key, p.n.x, p.n.y, p.n.z, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]);
      }
      let foot = select(0.0001, 1.5, (i & 1u) != 0u);
      heights[i] = vec2f(h, land_coverage(h, has_ocean(p.key), foot));
    }`;
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "qa_height" },
  });
  const fixed = 8192;
  const seeds = [0x57ac5f39, 0x93d7312c];
  const perSeed = 2 ** 21;
  const randomCount = perSeed * seeds.length;
  const count = fixed + randomCount + direct;
  let seed;
  const next = () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const xyz = new Float32Array(count * 4);
  const keys = new Uint32Array(xyz.buffer);
  const want = new Float32Array(count);
  // The first 8192 queries use actual planets. Reuse their decoded
  // terrain profiles across the independent random keys and directions.
  const profiles = new Float32Array(8 * fixed);
  const { Flight, Bodies } = prog.tables;
  for (let i = 0; i < count; i++) {
    const a = i * 4;
    if (i >= fixed + randomCount) {
      // Directly exercise the production slab, validating the offsets and
      // strides on all six planets of this system and their inner moons.
      if (i === fixed + randomCount) prog.actions.visit(8, 0, 0, 0);
      const k = (i - fixed - randomCount) % 12;
      const j = k + (k >= 6 ? 2 : 0);
      assert(Bodies.radius[j] > 0);
      const y = 1 - 2 * (Math.floor((i - fixed - randomCount) / 12) + 0.5) / 512;
      const radius = Math.sqrt(1 - y * y);
      xyz.set([radius * Math.cos(i * 2.39996323), y, radius * Math.sin(i * 2.39996323)], a);
      keys[a + 3] = Bodies.key[j];
      want[i] = prog.actions.surface_height(j, xyz[a], xyz[a + 1], xyz[a + 2]);
      continue;
    }
    if (i >= fixed) {
      if ((i - fixed) % perSeed === 0) seed = seeds[(i - fixed) / perSeed];
      const y = next() * 2 - 1;
      const angle = next() * 2 * Math.PI;
      const radius = Math.sqrt(1 - y * y);
      xyz.set([radius * Math.cos(angle), y, radius * Math.sin(angle)], a);
    } else if (i % 8 === 0) {
      prog.actions.visit((i & 8) ? i - 2147483648 : i, 2147483647 - i, -i, 0);
      xyz.set(Flight.normal, a);
    } else {
      const y = 1 - 2 * (i + 0.5) / (fixed);
      const r = Math.sqrt(1 - y * y);
      xyz[a] = Math.cos(i * 2.39996323) * r;
      xyz[a + 1] = y;
      xyz[a + 2] = Math.sin(i * 2.39996323) * r;
    }
    const m = 8 * (i % fixed);
    if (i < fixed) {
      const j = i % prog.tables.System.planet_count[0];
      keys[a + 3] = Bodies.key[j];
      profiles.set([Bodies.morph_ridge[j], Bodies.morph_canyon[j], Bodies.morph_karst[j], Bodies.morph_mesa[j],
        Bodies.morph_crater[j], Bodies.morph_caldera[j], Bodies.morph_shelf[j], Bodies.morph_warp[j]], m);
      want[i] = prog.actions.surface_height(j, xyz[a], xyz[a + 1], xyz[a + 2]);
    } else {
      keys[a + 3] = Math.floor(next() * 4294967296);
      want[i] = prog.actions.planet_height(keys[a + 3], xyz[a], xyz[a + 1], xyz[a + 2],
        profiles[m], profiles[m + 1], profiles[m + 2], profiles[m + 3],
        profiles[m + 4], profiles[m + 5], profiles[m + 6], profiles[m + 7]);
    }
  }
  const tables = createTableBuffers(device, engine.HULL_LAYOUT, ["Bodies"]);
  const input = device.createBuffer({ size: xyz.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const weights = device.createBuffer({ size: profiles.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const output = device.createBuffer({ size: want.byteLength * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  try {
    tables.uploadTable(prog, "Bodies");
    device.queue.writeBuffer(input, 0, xyz);
    device.queue.writeBuffer(weights, 0, profiles);
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 1, resource: { buffer: tables.buffers.Bodies } },
        { binding: 18, resource: { buffer: input } }, { binding: 19, resource: { buffer: output } },
        { binding: 42, resource: { buffer: weights } },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(row / 64, Math.ceil(count / row));
    pass.end();
    const got = new Float32Array(await readBytes(device, encoder, output));
    const errors = new Float32Array(count);
    const maxima = Array.from({ length: 8 }, () => ({ error: -1 }));
    const gpuBits = new Uint32Array(got.buffer);
    const wasmBits = new Uint32Array(want.buffer);
    let sea = 0, land = 0, shore = 0, bitMismatches = 0;
    for (let i = 0; i < count; i++) {
      const h = got[2 * i], mask = got[2 * i + 1];
      const error = Math.abs(h - want[i]) * 1000;
      errors[i] = error;
      if (gpuBits[2 * i] !== wasmBits[i]) bitMismatches++;
      const key = keys[i * 4 + 3];
      assert(Number.isFinite(mask) && mask >= 0 && mask <= 1);
      if (!prog.actions.has_ocean(key)) {
        assert.equal(mask, 1, "A dry depression was classified as ocean");
        land++;
      } else {
        assert.equal(mask >= 0.5, h >= 0, "Orbital and terrain coastlines disagree");
        if (mask > 0 && mask < 1) shore++;
        if (mask < 0.5) sea++;
        else land++;
      }
      const k = prog.actions.biome(key);
      if (error > maxima[k].error) maxima[k] = { error, key, n: [...xyz.subarray(i * 4, i * 4 + 3)], gpu: h, wasm: want[i] };
    }
    errors.sort();
    assert(errors.every(Number.isFinite));
    assert(land > 0 && sea > 0 && shore > 0);
    const result = { count, randomCount, direct, bitMismatches, land, sea, shore, maxMeters: errors.at(-1), p99Meters: errors[Math.floor(count * 0.99)],
      maxByClimate: maxima.map(m => m.error) };
    if (bitMismatches) console.log("Terrain outliers", maxima.filter(m => m.error > 0));
    console.log("Terrain Wasm/WGSL", result);
    assert(result.maxMeters < 0.5, "Terrain mismatch reached half a metre");
    assert.equal(bitMismatches, 0, "Different Wasm and GPU terrain bits");
    return result;
  } finally {
    input.destroy();
    tables.destroy();
    weights.destroy();
    output.destroy();
  }
}

// Read the production patch builder and its exact vertex transform on both
// sides of a CDLOD split. Image-space motion alone cannot distinguish true
// forward parallax from vertices moving on the planet.
async function patchMotion(device, engine, prog) {
  const { HULL_LAYOUT, PATCH_CELLS: cells, TILE_BYTES, SCENE_BINDINGS } = engine;
  const columns = cells + 1;
  const count = columns * columns;
  const cap = HULL_LAYOUT.tables.Patches.capacity;
  const code = engine.scene + `
    @group(0) @binding(18) var<storage, read_write> vertices: array<vec4f>;
    @compute @workgroup_size(128)
    fn qa_vertex(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) id: u32) {
      let pid = group.x;
      let slot = patches.slot[pid];
      for (var i = id; i < SAMPLES; i += 128u) {
        let v = patch_sample(i, pid, false);
        let k = (pid * SAMPLES + i) * 2u;
        vertices[k] = terrain[slot].samples[i].point;
        vertices[k + 1u] = vec4f(v.p, v.elevation);
      }
    }`;
  const module = device.createShaderModule({ code });
  const [build, sample] = await Promise.all(["build_patches", "qa_vertex"].map(entryPoint =>
    device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } })));
  const tables = createTableBuffers(device, HULL_LAYOUT, ["Flight", "Bodies", "System", "Patches"]);
  const { Flight: cam, Bodies: worlds, System: system_state, Patches: patches } = tables.buffers;
  const tiles = device.createBuffer({ size: TILE_BYTES * cap, usage: GPUBufferUsage.STORAGE });
  const tile_ids = device.createBuffer({ size: cap * 4, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  const order = new Uint32Array(tile_ids.getMappedRange());
  for (let i = 0; i < cap; i++) order[i] = i;
  tile_ids.unmap();
  const vertices = device.createBuffer({ size: count * cap * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const dummyOcean = device.createTexture({ size: [1, 1], format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING });
  const dummySmp = device.createSampler({ minFilter: "linear", magFilter: "linear" });
  try {
    const bake = createShaderBindGroup(device, build, SCENE_BINDINGS.build_patches, 0, {
      cam, worlds, system_state, patches, bake_tiles: tiles, tile_ids,
    });
    const read = device.createBindGroup({
      layout: sample.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: cam } }, { binding: 1, resource: { buffer: worlds } },
        { binding: 5, resource: { buffer: patches } }, { binding: 9, resource: dummySmp },
        { binding: 14, resource: dummyOcean.createView() }, { binding: 17, resource: { buffer: tiles } },
        { binding: 18, resource: { buffer: vertices } },
      ],
    });
    prog.actions.reset();
    prog.actions.toggle_tour();
    const { Flight, Bodies, Patches } = prog.tables;
    let previous;
    let stableVertices = 0, movedSlots = 0, childVertices = 0, maxError = 0, sharedEdges = 0;
    for (let frame = 1; frame <= 360; frame++) {
      prog.actions.step(1 / 120);
      if (frame < 20) continue;
      for (const table of ["Flight", "Bodies", "System", "Patches"]) tables.uploadTable(prog, table);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(build);
      pass.setBindGroup(0, bake);
      pass.dispatchWorkgroups(Patches.len);
      pass.setPipeline(sample);
      pass.setBindGroup(0, read);
      pass.dispatchWorkgroups(Patches.len);
      pass.end();
      const data = new Float32Array(await readBytes(device, encoder, vertices));
      const eye = Array.from(Flight.normal.slice(0, 3), q => q * (Bodies.radius[0] + Flight.height[0]));
      const offsets = new Map();
      const slots = new Map();
      for (let row = 0; row < Patches.len; row++) {
        const face = Patches.face[row], lod = Patches.lod[row];
        const u = (1 + Patches.u0[row]) / Patches.size[row];
        const v = (1 + Patches.v0[row]) / Patches.size[row];
        const key = [face, lod, u, v].join();
        const start = row * count * 8;
        for (let k = start; k < start + count * 8; k++) {
          assert(Number.isFinite(data[k]), "Invalid terrain sample on " + key);
        }
        // Both tiles must give exactly the same point, height and
        // transformed position on a shared edge at the same level.
        for (const [du, dv, stride] of [[1, 0, columns], [0, 1, 1]]) {
          const adjacent = offsets.get([face, lod, u - du, v - dv].join());
          if (adjacent === undefined) continue;
          for (let i = 0; i <= cells; i++) {
            const a = start + i * stride * 8;
            const b = adjacent + (i * stride + (du ? cells : cells * columns)) * 8;
            for (let c = 0; c < 8; c++) {
              assert.equal(data[a + c], data[b + c], "Terrain seam on " + key);
            }
            sharedEdges++;
          }
        }
        offsets.set(key, start);
        slots.set(key, Patches.slot[row]);
        if (!previous) continue;
        const prior = previous.offsets.get(key);
        if (prior !== undefined) {
          if (Patches.slot[row] !== previous.slots.get(key)) movedSlots++;
          for (let k = 0; k < count * 8; k += 8) {
            for (let c = 0; c < 4; c++) {
              assert.equal(data[start + k + c], previous.data[prior + k + c], "World sample changed at " + key);
            }
          }
          stableVertices += count;
          continue;
        }
        const parent = previous.offsets.get([face, lod - 1, u >> 1, v >> 1].join());
        if (parent === undefined) continue;
        for (let k = 0; k < count; k++) {
          const x = (k % columns + (u & 1) * cells) / 2;
          const y = (Math.floor(k / columns) + (v & 1) * cells) / 2;
          const flip = (Math.floor(x) ^ Math.floor(y)) & 1;
          const a = Math.floor(x) + columns * (flip ? Math.ceil(y) : Math.floor(y));
          const b = Math.ceil(x) + columns * (flip ? Math.floor(y) : Math.ceil(y));
          for (let c = 0; c < 3; c++) {
            const mid = (previous.data[parent + a * 8 + 4 + c] + previous.data[parent + b * 8 + 4 + c]) / 2;
            const error = data[start + k * 8 + 4 + c] + eye[c] - (mid + previous.eye[c]);
            maxError = Math.max(maxError, Math.abs(error));
          }
          childVertices++;
        }
      }
      previous = { offsets, slots, eye, data };
      if (childVertices >= 4 * count) break;
    }
    assert(stableVertices > 0 && movedSlots === 0, `Expected 0 GPU slot churn for unchanged patches, got ${movedSlots}`);
    assert(childVertices >= 4 * count, "The replay did not cross a complete patch split");
    assert(maxError < 0.0001, "Split moved a world vertex by " + maxError * 1000 + " m");
    assert(sharedEdges > 0, "Expected shared terrain edges");
    const result = { stableVertices, movedSlots, childVertices, sharedEdges, maxSplitErrorMeters: maxError * 1000 };
    console.log("GPU patch positions", result);
    return result;
  } finally {
    tile_ids.destroy();
    dummyOcean.destroy();
    vertices.destroy();
    tiles.destroy();
    tables.destroy();
  }
}

// A fixed point under a fixed sun should only move by whole shadow
// texels as the camera tracks the fjord.
async function shadowLock(device, engine, prog) {
  prog.actions.reset();
  prog.actions.toggle_tour();
  const f = prog.tables.Flight;
  const sun = f.sun.slice();
  const anchor = f.shadow_anchor.slice();
  const code = engine.scene + `
    @group(0) @binding(18) var<storage, read_write> pixel: vec2f;
    @compute @workgroup_size(1)
    fn qa_shadows() {
      let eye = (cam.normal - cam.shadow_anchor + cam.remainder) * worlds.radius[cam.home] + cam.normal * cam.height;
      let p = vec3f(0.041, -0.027, 0.016) - eye;
      pixel = light_space(p).xy * cam.shadow_size * 0.5;
    }`;
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "qa_shadows" },
  });
  const tables = createTableBuffers(device, engine.HULL_LAYOUT, ["Flight", "Bodies"]);
  const pixel = device.createBuffer({ size: 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  try {
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: tables.buffers.Flight } },
        { binding: 1, resource: { buffer: tables.buffers.Bodies } },
        { binding: 18, resource: { buffer: pixel } },
      ],
    });
    tables.uploadTable(prog, "Bodies");
    let first, movement = 0, maxDriftTexels = 0;
    for (let frame = 0; frame <= 120; frame++) {
      if (frame) prog.actions.step(1 / 120);
      if (frame % 6) continue;
      assert.deepEqual(f.shadow_anchor, anchor);
      f.sun.set(sun);
      tables.uploadTable(prog, "Flight");
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(1);
      pass.end();
      const point = new Float32Array(await readBytes(device, encoder, pixel));
      first ??= point;
      for (let i = 0; i < point.length; i++) {
        const shift = point[i] - first[i];
        movement = Math.max(movement, Math.abs(shift));
        maxDriftTexels = Math.max(maxDriftTexels, Math.abs(shift - Math.round(shift)));
      }
    }
    assert(movement > 2, "Shadow probe did not cross enough texels");
    assert(maxDriftTexels < 0.002, "Shadow projection crawls under translation");
    console.log("Shadow texel lock", { movement, maxDriftTexels });
    return { movement, maxDriftTexels };
  } finally {
    pixel.destroy();
    tables.destroy();
  }
}

async function catalogue(device, engine, prog) {
  const { HULL_LAYOUT, STARS, ENTRY_POINTS, ENTRY_BINDINGS, compute } = engine;
  const tables = createTableBuffers(device, HULL_LAYOUT, ["Stars", "System"], {
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  try {
    const pipeline = await device.createComputePipelineAsync({
      layout: "auto", compute: { module: device.createShaderModule({ code: compute }), entryPoint: ENTRY_POINTS.chart_stars },
    });
    const { Stars, System } = tables.buffers;
    const group = createShaderBindGroup(device, pipeline, ENTRY_BINDINGS.chart_stars, 0, {
      _tbl_Stars: Stars, _tbl_System: System,
    });
    prog.actions.reset();
    prog.actions.visit(-2147483648, 141421, 2147483647, 0);
    tables.uploadTable(prog, "System");
    tables.uploadTable(prog, "Stars");
    prog.actions.chart_stars_dispatch(0, STARS);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(STARS / 64));
    pass.end();
    const bytes = await readBytes(device, encoder, Stars);
    let maxError = 0;
    for (const column of ["x", "y", "z", "mag"]) {
      const expected = prog.tables.Stars[column];
      const actual = new Float32Array(bytes, expected.byteOffset - prog.tables.Stars.baseOffset, STARS);
      for (let i = 0; i < STARS; i++) maxError = Math.max(maxError, Math.abs(expected[i] - actual[i]));
    }
    assert(maxError < 0.00001, "Inconsistent star catalogue across backends");
    console.log("Wasm/WebGPU catalogue", STARS, "stars, maximum error", maxError);
    return { count: STARS, maxError };
  } finally {
    tables.destroy();
  }
}

async function particles(device, engine, prog) {
  const { HULL_LAYOUT, PARTICLES, GPU_TABLES, TUNE_SPACES, ENTRY_BINDINGS, compute } = engine;
  const space = TUNE_SPACES.drift;
  const tables = createTableBuffers(device, HULL_LAYOUT, ["Flight", "Bodies", "Particles"], {
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  const { Flight, Bodies, Particles } = tables.buffers;
  const { mode, gain } = GPU_TABLES.Particles.columns;
  assert(!("phase" in GPU_TABLES.Particles.columns));
  const configs = space.workgroups.flatMap(workgroup => space.items.flatMap(items =>
    space.vecs.map(vec => ({ workgroup, items, vec }))));
  const cases = [
    { at: 0.5, modes: [] }, { at: 24.53, modes: [1] }, { at: 36.5, modes: [1] },
    { at: 41, modes: [1, 2] }, { at: 42.1, modes: [2] }, { at: 47.925, modes: [] },
    { at: 47.925, modes: [], start: [-3, 0, 0, 0] },
    { at: 3.125, modes: [], transfer: true }, { at: 5.5, modes: [4], dive: true },
    { at: 0.90, modes: [4, 5], plunge: true },
    { at: 2, modes: [0], sector: [193, 0, 0, 1], vista: 42, kind: 1, height: 0.008 },
    { at: 2, modes: [0], sector: [307, 0, 0, 3], kind: 2 },
    { at: 2, modes: [0], sector: [160, 0, 0, 0], kind: 3 },
    { at: 2, modes: [0], sector: [46, 0, 0, 0], kind: 4 },
    { at: 2, modes: [0], sector: [217, 0, 0, 2], kind: 5 },
    { at: 2, modes: [0], sector: [-237, 0, 0, 5], vista: 25, kind: 6, height: prog.actions.cloud_base_km() },
    { at: 2, modes: [0], sector: [2649, 0, 0, 0], kind: 7 },
    { at: 0.5, modes: [], warp: 0.01 },
    { at: 0.5, modes: [], supercruise: 0.1 },
    { at: 0.2, modes: [2], jump: true },
    { at: 2, modes: [2], manual: "planet" },
    { at: 3, modes: [2], manual: "outward" },
  ];
  try {
    const kernels = await Promise.all(configs.map(async (config) => {
      const variant = specializeComputeWgsl(compute, space, config);
      const pipeline = await device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: device.createShaderModule({ code: variant.code }), entryPoint: variant.entryPoint },
      });
      const group = createShaderBindGroup(device, pipeline, ENTRY_BINDINGS.drift, 0, {
        _tbl_Flight: Flight, _tbl_Bodies: Bodies, _tbl_Particles: Particles,
      });
      const groups = Math.ceil(PARTICLES / (variant.workgroupSize * variant.elementsPerInvocation));
      return { config, pipeline, group, groups };
    }));
    assert.equal(kernels.length, 12);
    const lattice = [];
    for (const sample of cases) {
      prog.actions.reset();
      if (sample.sector) prog.actions.visit(...sample.sector);
      // Pin the precipitation cell independently of the terrain-dependent arrival ranking.
      if (sample.vista !== undefined) assert(prog.actions.sample_vista(sample.sector[3], sample.vista) > 0);
      if (sample.start) prog.actions.visit(...sample.start);
      if (sample.manual) {
        const { Flight: f, Helm: h } = prog.tables;
        if (sample.manual === "planet") {
          prog.actions.visit(1712, 0, 0, 24);
          prog.actions.lock_body(5);
        } else {
          prog.actions.visit(36, 0, 0, 24);
          prog.actions.take_control();
          f.forward.set(f.normal);
          f.up.set(f.tangent);
        }
        h.thrust[0] = h.boost[0] = 1;
      } else if (sample.jump) {
        prog.actions.jump();
      } else if (sample.transfer) {
        prog.actions.select_target(1);
        prog.actions.orbit_land();
      } else if (sample.dive || sample.plunge) {
        prog.actions.dive_ocean();
      } else {
        prog.actions.toggle_tour();
      }
      for (let i = 0; i < Math.round(sample.at * 120); i++) prog.actions.step(1 / 120);
      if (sample.warp !== undefined) prog.tables.Flight.warp[0] = sample.warp;
      if (sample.supercruise !== undefined) prog.tables.Flight.supercruise[0] = sample.supercruise;
      if (sample.height !== undefined) prog.tables.Flight.height[0] = sample.height;
      tables.uploadTable(prog, "Flight");
      tables.uploadTable(prog, "Bodies");
      let baseline;
      for (const { config, pipeline, group, groups } of kernels) {
        const encoder = device.createCommandEncoder();
        // Compare a cold single dispatch with repeated overwrites of
        // live output. No row may carry any state between dispatches.
        if (!baseline) encoder.clearBuffer(Particles, 8);
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(groups);
        if (baseline) pass.dispatchWorkgroups(groups);
        pass.end();
        const bytes = Buffer.from(await readBytes(device, encoder, Particles));
        if (!baseline) {
          const modes = new Uint32Array(bytes.buffer, mode.relOffset, PARTICLES);
          const gains = new Float32Array(bytes.buffer, gain.relOffset, PARTICLES);
          assert(gains.every(x => Number.isFinite(x) && x >= 0));
          const live = new Set();
          for (let i = 0; i < PARTICLES; i++) {
            if (gains[i] > 0) live.add(modes[i]);
          }
          assert.deepEqual([...live].sort(), sample.modes, "Active particle modes at " + JSON.stringify(sample));
          assert(modes.every(x => [0, 1, 2, 4, 5, 255].includes(x)));
          const f = prog.tables.Flight, b = prog.tables.Bodies, j = f.home[0];
          if (sample.start) assert.equal(b.density[j], 0);
          if (live.has(1)) {
            assert(b.density[j] > 0 && f.height[0] > 28 && f.orbit_lod[0] < 1);
            const [x, y, z] = ["x", "y", "z"].map(name =>
              new Float32Array(bytes.buffer, GPU_TABLES.Particles.columns[name].relOffset, PARTICLES));
            for (let i = 0; i < PARTICLES; i++) {
              if (modes[i] !== 1 || gains[i] === 0) continue;
              const radius = Math.hypot(x[i], z[i]);
              assert(radius >= b.inner[j] - 1e-6 && radius <= b.outer[j] + 1e-6 && Math.abs(y[i]) < 0.014);
            }
          }
          if (live.has(2)) {
            assert(f.warp_phase[0] > 0);
            if (sample.manual) {
              assert.equal(f.warp[0], 0);
              if (sample.manual === "planet") assert(f.supercruise[0] > 0.3 && f.supercruise[0] < 0.6);
              else assert(f.supercruise[0] >= 0.6);
            } else if (sample.jump) {
              assert(f.warp[0] > 0.01 && f.warp[0] <= 0.02);
            } else {
              assert(f.warp[0] > 0.02);
            }
            const [x, y, z, tail] = ["x", "y", "z", "tail"].map(name =>
              new Float32Array(bytes.buffer, GPU_TABLES.Particles.columns[name].relOffset, PARTICLES));
            let visible = 0;
            for (let i = 0; i < PARTICLES; i++) {
              if (modes[i] !== 2) continue;
              assert(z[i] >= 0.18 && z[i] < 10.58, "Invalid ribbon phase");
              assert(Number.isFinite(tail[i]) && tail[i] > 0);
              // Manual flight has no hyperdrive deflection. Use the
              // production gain cutoff and project each ribbon head.
              if (sample.manual && gains[i] >= 0.001 && Math.abs(x[i]) * f.focal[0] <= z[i] * f.aspect[0]
                && Math.abs(y[i]) * f.focal[0] <= z[i]) visible++;
            }
            if (sample.manual) {
              assert(visible > 0, "No speed ribbons in view");
              console.log("Manual ribbons above the vertex cutoff", sample.manual, visible);
            }
          }
          if (sample.plunge) {
            const [x, y, z] = ["x", "y", "z"].map(name =>
              new Float32Array(bytes.buffer, GPU_TABLES.Particles.columns[name].relOffset, PARTICLES));
            let drops = 0;
            for (let i = 0; i < PARTICLES; i++) {
              if (modes[i] !== 5 || gains[i] === 0) continue;
              drops++;
              const d = Math.hypot(x[i] - f.impact[0], y[i] - f.impact[1], z[i] - f.impact[2]);
              assert(d > 0 && d < 0.04, "Spray detached from the impact point");
            }
            assert(drops > 200 && f.impact_time[0] > 0 && f.splash[0] > 0);
          }
          if (sample.dive) assert.equal(f.submerged[0], 1);
          if (sample.sector || sample.dive) {
            if (sample.sector) assert.equal(b.weather_kind[j], sample.kind);
            const [x, y, z, vx, vy, vz, tail] = ["x", "y", "z", "vx", "vy", "vz", "tail"].map(name =>
              new Float32Array(bytes.buffer, GPU_TABLES.Particles.columns[name].relOffset, PARTICLES));
            const eye = f.normal.slice(0, 3).map(n => n * (b.radius[j] + f.height[0]));
            for (let i = 0; i < PARTICLES; i++) {
              if (gains[i] === 0) continue;
              assert(Math.hypot(x[i] - eye[0], y[i] - eye[1], z[i] - eye[2]) < (sample.dive ? 0.056 : 0.089));
              if (sample.dive) assert(Math.hypot(x[i], y[i], z[i]) < b.radius[j]);
              if (sample.kind === 1 || sample.kind === 6) {
                const d = Math.hypot(x[i], y[i], z[i]);
                const n = [x[i] / d, y[i] / d, z[i] / d];
                const height = d - b.radius[j];
                const ground = n.map(v => v * b.radius[j]);
                const pressure = prog.actions.storm_cell(b.key[j], ...ground, f.time[0]);
                const lat = n.reduce((sum, v, k) => sum + v * b.pole[4 * j + k], 0);
                const front = prog.actions.moist_front(pressure, b.cloud_cover[j], lat);
                const end = Math.hypot(x[i] - tail[i] * vx[i], y[i] - tail[i] * vy[i], z[i] - tail[i] * vz[i]);
                assert(prog.actions.rain_front(front) > 0, "Drop outside wet cell");
                assert(Math.max(d, end) - b.radius[j] < prog.actions.cloud_base_km(), "Drop above cloud base");
                assert(height > Math.max(0, prog.actions.surface_height(j, ...n)), "Drop below ground");
              }
              assert(Math.hypot(vx[i], vy[i], vz[i]) > 0);
            }
          }
          baseline = bytes;
        }
        if (!bytes.equals(baseline)) {
          const differences = {};
          for (const [column, { relOffset }] of Object.entries(GPU_TABLES.Particles.columns)) {
            const expected = new Uint32Array(baseline.buffer, baseline.byteOffset + relOffset, PARTICLES);
            const actual = new Uint32Array(bytes.buffer, bytes.byteOffset + relOffset, PARTICLES);
            let changed = 0, first = -1;
            for (let k = 0; k < PARTICLES; k++) {
              if (actual[k] === expected[k]) continue;
              if (first < 0) first = k;
              changed++;
            }
            if (changed) differences[column] = { changed, first, expected: expected[first], actual: actual[first] };
          }
          assert.fail("Particle bytes differ on " + JSON.stringify({ sample, config, differences }));
        }
      }
      if (sample.sector || sample.dive) {
        // Cross two cell widths, with the clock stopped. Index-based random
        // positions or a camera-relative box cannot survive this move.
        const f = prog.tables.Flight, b = prog.tables.Bodies;
        const distance = sample.dive ? 0.017 : 0.027;
        const radius = b.radius[f.home[0]] + f.height[0];
        const angle = distance / radius;
        const from = f.normal.slice(0, 3);
        f.normal.set(from.map((v, i) => v * Math.cos(angle) + f.tangent[i] * Math.sin(angle)));
        f.forward.set(f.right.subarray(0, 3));
        tables.uploadTable(prog, "Flight");
        const { pipeline, group, groups } = kernels[0];
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(groups);
        pass.end();
        const after = await readBytes(device, encoder, Particles);
        const liveCells = (buffer) => {
          const fields = ["x", "y", "z", "vx", "vy", "vz", "tint"].map(name =>
            new Uint32Array(buffer, GPU_TABLES.Particles.columns[name].relOffset, PARTICLES));
          const gains = new Float32Array(buffer, gain.relOffset, PARTICLES);
          const cells = new Map();
          for (let i = 0; i < 18 ** 3; i++) {
            if (gains[i] > 0) cells.set(fields.map(field => field[i]).join(), i);
          }
          return cells;
        };
        const earlier = liveCells(baseline.buffer);
        const moved = liveCells(after);
        let shared = 0, reindexed = 0;
        for (const [key, oldIndex] of earlier) {
          const nextIndex = moved.get(key);
          if (nextIndex === undefined) continue;
          shared++;
          if (nextIndex !== oldIndex) reindexed++;
        }
        assert(earlier.size > 0 && shared > earlier.size / 2 && reindexed === shared,
          "No world-space particle overlap after translation: " + JSON.stringify({ shared, reindexed, size: earlier.size }));
        lattice.push({ mode: sample.modes[0], weather: sample.kind, translationMetres: distance * 1000, active: earlier.size, shared, reindexed });
      }
    }
    const result = { schedules: kernels.length, workloads: cases.length, bytes: Particles.size, lattice };
    console.log("Byte-identical particle schedules", result);
    return result;
  } finally {
    tables.destroy();
  }
}

// Hold the eye fixed and check the production dust pool against the
// areal law in ring-plane coordinates. Seeking back must be exact.
export async function checkRingMotion({ device, show, view, prog, engine }) {
  const { Flight: f, Bodies: b } = prog.tables;
  const { GPU_TABLES, PARTICLES } = engine;
  const j = f.home[0];
  assert(show.active.particles && f.height[0] > 28 && b.density[j] > 0);
  const time = f.time[0];
  const read = () => readBytes(device, device.createCommandEncoder(), show.particles);
  const before = await read();
  let common = 0, maxAngleError = 0;
  try {
    f.time[0] += 0.25;
    show.frame(view, 0);
    const after = await read();
    const [[x, y, z, gain, mode], [u, v, w, nextGain, nextMode]] = [before, after].map(buffer =>
      ["x", "y", "z", "gain", "mode"].map(name => {
        const ArrayType = name === "mode" ? Uint32Array : Float32Array;
        return new ArrayType(buffer, GPU_TABLES.Particles.columns[name].relOffset, PARTICLES);
      }));
    for (let i = 0; i < PARTICLES; i++) {
      if (mode[i] !== 1 || gain[i] === 0) continue;
      assert.equal(nextMode[i], 1);
      assert.equal(nextGain[i], gain[i]);
      assert.equal(v[i], y[i]);
      const radius = Math.hypot(x[i], z[i]);
      assert(radius >= b.inner[j] - 1e-6 && radius <= b.outer[j] + 1e-6);
      assert(Math.abs(radius - Math.hypot(u[i], w[i])) < 0.000003, "Ring dust drifted radially");
      const swept = Math.atan2(x[i] * w[i] - z[i] * u[i], x[i] * u[i] + z[i] * w[i]);
      const expected = 0.025 * (f.time[0] - time) / radius ** 1.5;
      maxAngleError = Math.max(maxAngleError, Math.abs(swept - expected));
      common++;
    }
    assert(common > 0 && maxAngleError < 0.000003, "Invalid Kepler orbit");
  } finally {
    f.time[0] = time;
    show.frame(view, 0);
  }
  assert(Buffer.from(before).equals(Buffer.from(await read())), "Ring dust changed after seek");
  console.log("Ring orbits", { common, maxAngleError });
  return { common, maxAngleError };
}

// CPU preparation and GPU work run on the production path. Only the
// harness waits for completion, then maps all timestamps in one batch.
// Include the first frame of each arrival and the first FFT dispatch.
export async function checkArrivalPacing(dawn, measureFrames) {
  const { device, prog, show, size, guard } = dawn;
  const { actions: a, tables: { System, Flight, Bodies, Vista } } = prog;
  const { active, arrival } = show;
  const dt = 1 / 120;
  const rows = [];
  const advance = count => {
    for (let i = 0; i < count; i++) a.step(dt);
  };
  assert.equal(size.width, 3456);
  assert.equal(size.height, 2234);
  // Save the real descent before measuring. Advancing 5900 ticks with
  // the display suspended between live frames put the GPU to sleep.
  // The restored descent gets a cold planet switch and no GPU warmup.
  const slab = new Uint8Array(prog.memory.buffer);
  a.visit(0, 0, 0, 0);
  a.orbit_land();
  advance(4400);
  a.orbit_land();
  advance(1500);
  assert(Flight.height[0] > 12);
  const descent = slab.slice();
  // Allocate the resized target on the departure star. A jump also
  // includes the final 65 survey ticks.
  a.visit(0, 0, 0, 24);
  do { show.frame(dawn.view, dt); } while (!arrival.ready);
  await device.queue.onSubmittedWorkDone();
  const before = guard.getStats().bindGroupsCreated;
  const writes = new Set();
  const queue = device.queue;
  const write = queue.writeBuffer;
  const buffer = GPUBuffer.prototype;
  const mapped = buffer.getMappedRange;
  let encoding = false, redundantWrites = 0, syncReads = 0, totalWrites = 0;
  queue.writeBuffer = function(target, offset, data, begin, count) {
    if (encoding) {
      if (writes.has(target)) redundantWrites++;
      writes.add(target);
      totalWrites++;
    }
    return write.call(this, target, offset, data, begin, count);
  };
  buffer.getMappedRange = function(offset, count) {
    if (encoding) syncReads++;
    return mapped.call(this, offset, count);
  };
  async function measure(label, count) {
    let first = -1, published = -1, maxBakes = 0, survey = 0, cpuPeak = 0;
    const row = await measureFrames(dawn, label, count, i => {
      writes.clear();
      const start = performance.now();
      a.step(dt);
      survey = Math.max(survey, Vista.tested[0]);
      encoding = true;
      show.frame(dawn.view, dt);
      encoding = false;
      cpuPeak = Math.max(cpuPeak, performance.now() - start);
      if (arrival.frame === 1) first = i;
      if (first >= 0 && arrival.ready && published < 0) published = i;
      maxBakes = Math.max(maxBakes, arrival.bakes);
      const j = Flight.home[0];
      assert(!active.weather || Bodies.weather_intensity[j] > 0.01);
      assert(!active.ocean_fft || Bodies.ocean_flag[j] >= 0.5);
    });
    if (first >= 0) {
      assert(published >= first && published - first <= 2, "Terrain arrival missed its frame budget");
    }
    assert(maxBakes <= arrival.maxBakesPerFrame);
    if (row.wallOver120Hz) row.failures.push(label + " wall peak " + row.wallPeakMs + " ms at frame " + row.wallPeakFrame);
    if (!(row.gpuP95Ms < 5.5)) row.failures.push(label + " arrival GPU p95 " + row.gpuP95Ms + " ms");
    if (!(row.arrivalCpuPeakMs < 1)) row.failures.push(label + " arrival work " + row.arrivalCpuPeakMs + " ms");
    Object.assign(row, { first, published, maxBakes, survey, cpuPeak });
    console.log("Retina", label, { first, published, maxBakes, survey, cpuPeak,
      arrivalMs: row.arrivalCpuPeakMs, gpuP95Ms: row.gpuP95Ms, gpuPeakMs: row.gpuPeakMs, wallPeakMs: row.wallPeakMs,
      over120Hz: row.over120Hz, wallOver120Hz: row.wallOver120Hz });
    rows.push(row);
    return row;
  }
  try {
    a.jump_to(-366, 0, 0, 0);
    advance(186);
    const jump = await measure("sector crossing", 96);
    assert(jump.survey >= 300 && jump.first > 0 && System.sx[0] === -366);
    for (const [label, x, slot] of [
      ["bare crater", 0, 11], ["dry arrival", -366, 0], ["monsoon", -40, 0], ["cloud entry"], ["giant", 0, 3], ["surface skim", 0, 0],
    ]) {
      const cloud = label === "cloud entry";
      if (cloud) slab.set(descent);
      else a.visit(x, 0, 0, slot);
      if (label === "monsoon") assert.equal(Bodies.weather_kind[0], 1);
      const row = await measure(label, cloud ? 120 : 48);
      assert.equal(row.first, 0);
      if (cloud) assert(Flight.height[0] < 11.5 && Flight.height[0] > a.cloud_base_km());
    }
    assert(arrival.ready && active.shadows);
    assert(active.ocean_fft && Bodies.cloud_cover[0] > 0.02);
    a.dive_ocean();
    await measure("dive", 156);
    assert.equal(Flight.submerged[0], 1);
  } finally {
    queue.writeBuffer = write;
    buffer.getMappedRange = mapped;
  }
  const bindGroups = guard.getStats().bindGroupsCreated - before;
  assert(totalWrites > 0);
  assert.deepEqual({ redundantWrites, syncReads, bindGroups }, { redundantWrites: 0, syncReads: 0, bindGroups: 0 });
  return { rows, totalWrites, redundantWrites, syncReads, bindGroups };
}

export async function checkGpu(device, engine) {
  const prog = await engine.createProgram();
  try {
    return {
      terrain: await terrain(device, engine, prog),
      patches: await patchMotion(device, engine, prog),
      shadows: await shadowLock(device, engine, prog),
      catalogue: await catalogue(device, engine, prog),
      particles: await particles(device, engine, prog),
    };
  } finally {
    prog.dispose();
  }
}
