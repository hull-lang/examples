import assert from "node:assert/strict";
import { readBytes } from "./check-gpu.mjs";

// Use the live depth attachment, the actual low-resolution
// radiance field and the exact production reconstruction routine. Verify
// that a ridge carries only its short rain column and that a foreground
// ring has no light from the cloud deck behind it.
export async function checkCloudDepth({ engine, device, show, size, prog }) {
  const { Flight, Bodies } = prog.tables;
  const giant = Bodies.climate[Flight.home[0]] === 7;
  const { samples } = show.quality;
  const depth = samples === 4 ? "scene_depth" : "single_depth";
  const { cam, worlds, system_state, wrap_smp, cells, linear_smp, clouds, cloud_limit } = show.atmosphere;
  const code = engine.scene + `
    @group(0) @binding(18) var<storage, read_write> results: array<atomic<u32>, 10>;
    @compute @workgroup_size(8, 8)
    fn qa_occlusion(@builtin(global_invocation_id) id: vec3u) {
      let dims = textureDimensions(${depth});
      if (any(id.xy >= dims)) { return; }
      let uv = (vec2f(id.xy) + 0.5) / vec2f(dims);
      let q = (uv - 0.5) * vec2f(2.0 * cam.aspect, -2.0);
      let ray = sight(q);
      if (cloud_mode != GIANT_DECK && dot(ray, cam.normal) < 0.12) { return; }
      let j = u32(cam.home);
      let arc = cloud_interval(ray, worlds.radius[j], cloud_layer(cloud_mode == GIANT_DECK));
      if (arc.start < 1.0 || arc.path == 0.0) { return; }
      let eye = (cam.normal + cam.remainder) * (worlds.radius[j] + cam.height);
      let pixel = vec2i(id.xy);
      var edge = 0u;
      var reference = vec3f(0.0);
      for (var i = 0u; i < ${samples}u; i++) {
        let stop = ray_distance(textureLoad(${depth}, pixel, i), ray);
        let c = reconstruct_cloud(q, ray, stop);
        let actual = c.a;
        ${samples === 4 ? "reference += c.rgb + textureLoad(scene_color, pixel, i).rgb * (1.0 - actual);" : ""}
        if (cloud_mode == GIANT_DECK) {
          let limit = column_stop(stop, arc);
          if (limit == PRESSURE_HIT) {
            edge |= 4u;
            atomicAdd(&results[7], 1u);
            // At the 104 km test height the faceted pressure surface
            // lies within four kilometres of the nominal radius.
            let altitude = length(eye + stop * ray) - worlds.radius[j];
            if (altitude < -4.0 || altitude > 0.0) { atomicAdd(&results[8], 1u); }
          } else if (limit == FULL_COLUMN) {
            edge |= 8u;
            atomicAdd(&results[9], 1u);
          }
        }
        if (stop < select(1.0, arc.start, cloud_mode == GIANT_DECK)) {
          edge |= 1u;
          let weather_only = weather_column(j, eye, ray, stop, id.xy).a;
          let error = abs(actual - weather_only);
          atomicMax(&results[0], bitcast<u32>(error));
          atomicAdd(&results[1], 1u);
          if (error > 0.00392) { atomicAdd(&results[2], 1u); }
          if (i == 0u && ((id.x | id.y) & 3u) == 0u) {
            let full = march_column(ray, 2048.0, id.xy, arc, column_deck(ray, arc));
            if (full.light.a - weather_column(j, eye, ray, 2048.0, id.xy).a > 0.25) {
              atomicAdd(&results[3], 1u);
            }
          }
        } else if (stop > arc.start) {
          edge |= 2u;
          if (actual > 0.25) { atomicAdd(&results[4], 1u); }
        }
      }
      ${samples === 4 ? `
      // The fast path may share radiance only where the four independent
      // depth tests produce the same composite as resolving by hand.
      let mean = 0.25 * reference;
      let delta = abs(resolve_cloud(q, pixel) - mean) / max(vec3f(1.0), abs(mean));
      atomicMax(&results[6], bitcast<u32>(max(max(delta.x, delta.y), delta.z)));` : ""}
      // At 1x the edge can face either way. Test the adjacent pixels
      // on both axes against their own ray and the same cloud shell.
      if (${samples}u == 1u && edge == 1u) {
        let offsets = array<vec2i, 4>(vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1));
        for (var i = 0u; i < 4u; i++) {
          let other = pixel + offsets[i];
          if (any(other < vec2i(0)) || any(other >= vec2i(dims))) { continue; }
          let neighbour = (vec2f(other) + 0.5) / vec2f(dims);
          let direction = sight((neighbour - 0.5) * vec2f(2.0 * cam.aspect, -2.0));
          let bank = cloud_interval(direction, worlds.radius[j], cloud_layer(cloud_mode == GIANT_DECK));
          let depth = ray_distance(textureLoad(${depth}, other, 0), direction);
          if (bank.path > 0.0 && depth > bank.start) {
            edge |= 2u;
            break;
          }
        }
      }
      if ((edge & 3u) == 3u || (edge & 12u) == 12u) { atomicAdd(&results[5], 1u); }
    }`;
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto",
    compute: {
      module: device.createShaderModule({ code }), entryPoint: "qa_occlusion",
      constants: { cloud_mode: giant ? engine.CLOUD.giant : engine.CLOUD.mixed },
    },
  });
  const output = device.createBuffer({ size: 40, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  try {
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: cam } }, { binding: 1, resource: { buffer: worlds } },
        { binding: 2, resource: { buffer: system_state } }, { binding: 9, resource: wrap_smp },
        { binding: 13, resource: cells },
        { binding: 18, resource: { buffer: output } }, { binding: 22, resource: linear_smp },
        { binding: 23, resource: clouds }, { binding: samples === 4 ? 34 : 41, resource: show.atmosphere[depth] },
        { binding: 35, resource: cloud_limit },
        { binding: 45, resource: show.atmosphere.transmittance }, { binding: 46, resource: show.atmosphere.multiple },
        { binding: 47, resource: show.atmosphere.sky_lut }, { binding: 48, resource: show.atmosphere.aerial_lut },
        ...(samples === 4 ? [{ binding: 44, resource: show.atmosphere.scene_color }] : []),
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(size.width / 8), Math.ceil(size.height / 8));
    pass.end();
    const data = await readBytes(device, encoder, output);
    const [foreground, leaks, hidden, visible, mixed] = new Uint32Array(data, 4);
    const peakAlphaError = new Float32Array(data)[0];
    const peakResolveError = new Float32Array(data)[6];
    const result = { foreground, leaks, hidden, visible, mixed, peakAlphaError, peakResolveError };
    if (giant) {
      const [pressure, misplaced, sky] = new Uint32Array(data, 28);
      assert(pressure > size.width && sky > size.width);
      assert.equal(misplaced, 0, "A ring or sky sample was classified as the pressure surface");
      Object.assign(result, { pressure, misplaced, sky });
    }
    console.log("Cloud occlusion", result);
    assert(foreground > size.width && hidden > 0 && visible > size.width && mixed > 0);
    assert.equal(leaks, 0);
    assert(peakAlphaError < 1 / 255, "Cloud silhouette on a foreground sample");
    assert(peakResolveError < 0.00001, "Atmosphere disagrees with the four independent sample colours");
    return result;
  } finally {
    output.destroy();
  }
}

// Register the same physical columns at four heights on a frozen
// planet. Compare a real integrated orbital shell against an independent
// through-deck path, reversing the ray below the cloud base.
export async function checkCloudColumns({ engine, device, prog, show, view }) {
  const { actions, tables: { Flight } } = prog;
  const samples = 4096;
  const code = engine.scene + `
    @group(0) @binding(18) var<storage, read_write> opacity: array<vec4f>;
    @compute @workgroup_size(64)
    fn qa_columns(@builtin(global_invocation_id) id: vec3u) {
      let j = u32(cam.home);
      let layer = cloud_layer(false);
      let theta = TAU * fract(0.618033989 * f32(id.x));
      let y = 2.0 * (0.5 + f32(id.x)) / ${samples}.0 - 1.0;
      let axis = vec2f(cos(theta), sin(theta)) * sqrt(1.0 - y * y);
      let n = normalize(vec3f(axis.x, y, axis.y));
      let key = cloud_key(j, n);
      let r = key.radius;
      let span = layer.y - layer.x;
      let arc = CloudArc(-layer.y, span, span, 0.0);
      let globe = orbital_cloud(j, r * n, -n, arc, 1.0, vec4f(1.0)).light.a;
      let height = vec3f(90.0, layer.y, 0.245);
      let step = 0.2 * (layer.y - layer.x);
      var tau = vec3f(0.0);
      for (var i = 0u; i < 5u; i++) {
        let at = (0.5 + f32(i)) * step;
        let travel = vec3f(height.xy - layer.y + at, layer.x - height.z + at);
        for (var k = 0u; k < 3u; k++) {
          let eye = (r + height[k]) * n;
          let pos = eye + select(-n, n, k == 2u) * travel[k];
          let radius = length(pos);
          tau[k] += cloud_density(pos / radius, radius - r, key, cam.time).rho * step;
        }
      }
      opacity[id.x] = vec4f(globe, 1.0 - exp(-0.69 * tau));
      // Look straight up along the same pressure column. A wet sample
      // needs a parent bank, and no rain can start above the base.
      let eye = n * (r + height.z);
      let rain = weather_column(j, eye, n, WEATHER_REACH, id.xy).a;
      let above = weather_column(j, n * (r + layer.x), n, WEATHER_REACH, id.xy).a;
      let near = weather_column(j, eye, n, 0.03, id.xy).a;
      opacity[id.x + ${samples}u] = vec4f(rain, above, near, rain_front(key.front));
    }`;
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "qa_columns" },
  });
  const output = device.createBuffer({ size: samples * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  try {
    const { cam, worlds, system_state, wrap_smp, cells } = show.atmosphere;
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: cam } }, { binding: 1, resource: { buffer: worlds } },
        { binding: 2, resource: { buffer: system_state } }, { binding: 9, resource: wrap_smp },
        { binding: 13, resource: cells }, { binding: 18, resource: { buffer: output } },
        { binding: 22, resource: show.atmosphere.linear_smp },
        { binding: 45, resource: show.atmosphere.transmittance }, { binding: 46, resource: show.atmosphere.multiple },
        { binding: 47, resource: show.atmosphere.sky_lut },
      ],
    });
    const results = [];
    for (const address of [[0, 0, 0, 0], [-136, 131, 57, 1], [126, 0, 0, 1], [-237, 0, 0, 5]]) {
      actions.visit(...address);
      const wx = prog.tables.Bodies.weather_kind[Flight.home[0]];
      let previous;
      for (const time of [0.5, 43]) {
        Flight.time[0] = time;
        show.frame(view, 0);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(samples / 64);
        pass.end();
        const data = new Float32Array(await readBytes(device, encoder, output));
        let clear = 0, cloudy = 0, changed = 0, mismatch = 0, peak = 0, sum = 0, raining = 0;
        for (let i = 0; i < samples * 4; i += 4) {
          const orbital = data[i];
          const at = samples * 4 + i;
          assert.equal(data[at + 1], 0, "Rain above cloud base");
          assert.equal(data[at + 2], 0, "Near-field rain halo");
          if (data[at] > 0) {
            assert(data[at + 3] > 0 && orbital > 0.5, "Rain without a cloud bank");
            raining++;
          }
          if (orbital < 0.05) clear++;
          if (orbital > 0.65) cloudy++;
          if (previous && Math.abs(previous[i] - orbital) > 0.1) changed++;
          for (let k = 1; k <= 3; k++) {
            const error = Math.abs(data[i + k] - orbital);
            sum += error;
            peak = Math.max(peak, error);
            if (Math.abs(orbital - 0.5) > 1 / 255 && (data[i + k] > 0.5) !== (orbital > 0.5)) mismatch++;
          }
        }
        const mean = sum / (samples * 3);
        results.push({ address, time, samples, clear, cloudy, raining, changed, mismatch, peak, mean });
        assert.equal(raining > 0, wx === 1 || wx === 6);
        assert(clear > 100 && cloudy > 100 && (!previous || changed > 100));
        assert.equal(mismatch, 0);
        assert(peak < 1 / 255 && mean < 0.0001, "Cloud column drift " + JSON.stringify(results.at(-1)));
        previous = data;
      }
    }
    console.log("Registered cloud columns", results);
    return results;
  } finally {
    output.destroy();
  }
}
