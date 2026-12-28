struct OceanSample {
  dy: f32,
  grad: vec3f,
  foam: f32,
}
// Aperiodic planet-space drift bends all three wave bands.
fn sea_drift(p: vec3f) -> vec3f {
  let t = cam.time * 0.017;
  let drift = sin(p.yzx * 0.67 + p.zxy * 0.38 + t);
  let current = 0.32 * sin(p.yzx * 0.126 - p.zxy * 0.183);
  return current + 0.091 * drift + 0.012 * sin(p.zxy * 3.27 - 2.11 * drift - t);
}
fn sea_domain(p: vec3f) -> vec3f {
  return p + sea_drift(p);
}
// Blend in ZX before the other projections collapse onto their shared Y axis.
fn wave_weights(n: vec3f) -> vec3f {
  let weights = abs(n * XYZ);
  let extra = smoothstep(0.56, 0.90, weights.y);
  return normalize(vec3f(weights.zx + mix(0.43, 0.073, extra), 1.26 * extra));
}
fn projected_fft(p: vec3f, origin: vec3f, weights: vec3f, length_km: f32, foot: f32, tex: texture_2d<f32>) -> OceanSample {
  let texels = foot * (256.0 / length_km);
  let fade = 1.0 - smoothstep(6.0, 18.0, texels);
  if (fade <= 0.0) { return OceanSample(0.0, vec3f(0.0), 0.0); }
  let level = clamp(log2(max(1.0, texels)), 0.0, 3.0);
  let uv = p / length_km;
  // Wrap after rotation to retain the local phase on large worlds.
  let base = origin / length_km;
  let w = weights * fade;
  var g = vec3f(0.0);
  var dy = 0.0;
  var foam = 0.0;
  if (w.x > 0.005) {
    let a = textureSampleLevel(tex, wrap_smp, uv.xy + fract(base.xy), level) * w.x;
    g += vec3f(a.y, a.z, 0.0);
    dy += a.x;
    foam += a.w;
  }
  if (w.y > 0.005) {
    let rotated = ROTATE * uv.yz * GOLDEN + fract(ROTATE * base.yz * GOLDEN) + vec2f(0.33, 0.71);
    let b = textureSampleLevel(tex, wrap_smp, rotated, level + LOD_SHIFT) * w.y;
    let slope = transpose(ROTATE) * b.yz;
    g += vec3f(0.0, slope.x, slope.y);
    dy += b.x / GOLDEN;
    foam += b.w;
  }
  if (w.z > 0.0) {
    let third = transpose(ROTATE) * uv.zx * (2.0 / GOLDEN)
      + fract(transpose(ROTATE) * base.zx * (2.0 / GOLDEN)) + vec2f(0.79, 0.19);
    let c = textureSampleLevel(tex, wrap_smp, third, level + 1.0 - LOD_SHIFT) * w.z;
    let s = ROTATE * c.yz;
    g += vec3f(s.y, 0.0, s.x);
    dy += c.x * (GOLDEN * 0.5);
    foam += c.w;
  }
  return OceanSample(dy, g, foam * 0.71);
}
fn sample_fft_cascade(p: vec3f, origin: vec3f, n: vec3f, length_km: f32, foot: f32, tex: texture_2d<f32>) -> OceanSample {
  let wave = projected_fft(p * XYZ, origin * XYZ, wave_weights(n), length_km, foot, tex);
  let g = XYZ * wave.grad;
  return OceanSample(wave.dy, g - n * dot(g, n), wave.foam);
}
fn underwater_bg(ray: vec3f) -> vec3f {
  let j = u32(cam.home);
  let el = dot(ray, cam.normal);
  let mu = saturate(dot(ray, transmitted_sun(cam.normal)));
  let day = smoothstep(-0.1, 0.22, dot(cam.normal, cam.sun));
  let depth = exp(-cam.water_depth * 4.7 / worlds.clarity[j]);
  let shallow = worlds.water_shallow[j] * vec3f(0.25, 0.59, 0.72);
  let deep = worlds.water_deep[j] * vec3f(0.51, 0.78, 1.06);
  let col = mix(deep, shallow, 0.61 * smoothstep(-0.75, 0.87, el));
  return (col + shallow * 0.12 * cam.sun_visible * pow(mu, 9.0)) * (0.065 + day * depth);
}
// A caustic forms where the refracted footprint determinant vanishes. Dispersion shifts each focus.
fn wave_focus(uv: vec2f, depth: f32, spread: f32) -> vec3f {
  let field = textureSampleLevel(light_field, wrap_smp, uv, 0.0);
  let z = vec3f(0.247, 0.250, 0.253) * (depth + field.w * 0.001);
  let det = 1.0 + z * field.x + z * z * field.y;
  // Broaden each spectral peak but preserve its integral over det.
  let gain = inverseSqrt(1.0 + spread);
  return gain * exp((-3.2 * gain) * abs(det));
}
fn caustic_light(top: vec3f, depth: f32, footprint: f32) -> vec3f {
  if (depth > 0.43 || footprint > 0.009) { return vec3f(0.0); }
  let q = sea_domain(top) * XYZ;
  let swell = textureSampleLevel(ocean_c0, wrap_smp, q.xy / 1.42, 0.0);
  let advected = q + vec3f(swell.yz, -swell.z) * depth * 0.24 + 0.001 * swell.x;
  // Combine refracted disc and pixel variances in units of the fft_light stencil.
  let arc = worlds.radius[24] / max(1.0, length(worlds.pos[cam.home]));
  let radius = 0.75 * depth * arc;
  let scale = 256.0 / (2.0 * 0.1873);
  let spread = (footprint * footprint / 12.0 + radius * radius * 0.25) * scale * scale;
  let broad = wave_focus(advected.xy / 0.1873, depth, spread);
  let oblique = ROTATE * advected.yz * (GOLDEN / 0.1873) + vec2f(0.33, 0.71);
  let fine = wave_focus(oblique, depth * GOLDEN, spread * GOLDEN * GOLDEN);
  let fade = (1.0 - smoothstep(0.063, 0.43, depth)) * (1.0 - smoothstep(0.001, 0.009, footprint));
  return (0.83 * broad + 0.53 * fine) * fade;
}
// The FFT scratch channels integrate light to 22, 44, 88 and 176 m.
const WATER_STEP = 0.011;
@compute @workgroup_size(8, 8)
fn trace_shafts(@builtin(global_invocation_id) id: vec3u) {
  let uv = (vec2f(id.xy) + 0.5) / vec2f(textureDimensions(shaft_output));
  let ray = sight((uv - 0.5) * vec2f(2.0 * cam.aspect, -2.0));
  let n = cam.normal;
  let day = smoothstep(-0.06, 0.3, dot(cam.sun, n));
  if (day <= 0.0 || cam.water_depth >= 0.83) {
    textureStore(shaft_output, id.xy, vec4f(0.0));
    return;
  }
  let light = transmitted_sun(n);
  let mu = dot(ray, light);
  let phase = 0.044 * day * cam.sun_visible * phase_hg(mu, 0.68)
    * smoothstep(0.0, 0.8, mu) * smoothstep(0.0, 0.045, 1.0 - abs(mu));
  let slope = light / dot(light, n);
  let rate = dot(n, ray);
  let start = slope * cam.water_depth;
  let step = ray - slope * rate;
  let shadow_start = light_space(start);
  let shadow_step = light_space(start + step) - shadow_start;
  // Keep a stationary wave phase as the eye moves across the tangent plane.
  let east = bearing(n, 0.0);
  let plane = mat2x3f(east, cross(n, east));
  let radius = worlds.radius[cam.home];
  let anchor = cam.shadow_anchor * radius;
  let local = (n - cam.shadow_anchor + cam.remainder) * radius + start;
  let base = (sea_domain(anchor) * XYZ).xy + local * plane;
  let travel = step * plane;
  var sum = 0.0;
  var intensity = vec4f(0.0);
  for (var i = 0u; i < 16u; i++) {
    let d = (f32(i) + 0.21 + 0.58 * fract(0.618034 * f32(i))) * WATER_STEP;
    let depth = max(0.0, cam.water_depth - rate * d);
    // Negative trace contracts the refracted footprint.
    let trace = textureSampleLevel(light_field, wrap_smp, (base + travel * d) / 0.1873, 0.0).x;
    let gain = smoothstep(0.0, 1.35, -0.25 * depth * trace);
    let q = shadow_start + shadow_step * d;
    let clear = textureSampleCompareLevel(shade_map, shade_test, q.xy * vec2f(0.5, -0.5) + 0.5, q.z - 0.00002);
    sum += clear * gain * exp(-4.1 * depth / worlds.clarity[cam.home]);
    intensity = select(intensity, vec4f(sum), vec4u(i) == vec4u(1u, 3u, 7u, 15u));
  }
  textureStore(shaft_output, id.xy, intensity * phase / vec4f(2.0, 4.0, 8.0, 16.0));
}
fn water_column(c: vec3f, ray: vec3f, distance: f32) -> vec3f {
  let clip = project(ray);
  let uv = clip.xy * vec2f(0.5, -0.5) / max(0.001, clip.w) + 0.5;
  let step = 1.0 / vec2f(textureDimensions(shafts));
  let a = vec2f(0.72, 0.35) * step;
  let b = vec2f(-0.35, 0.72) * step;
  let offsets = array<vec2f, 4>(a, -a, b, -b);
  var flux = vec4f(0.0);
  for (var i = 0u; i < 4u; i++) { flux += 0.25 * textureSampleLevel(shafts, linear_smp, uv + offsets[i], 0.0); }
  let weight = saturate(distance / (WATER_STEP * vec3f(2.0, 4.0, 8.0)) - 1.0);
  let beams = vec3f(0.41, 1.04, 1.29) * (flux.x + dot(flux.yzw - flux.xyz, weight));
  let path = distance * (1.0 + 0.42 * smoothstep(0.12, 0.4, cam.water_depth));
  let ext = exp(-path / worlds.clarity[cam.home] * vec3f(15.5, 6.1, 4.6));
  let haze = underwater_bg(ray) + beams;
  return c * ext + haze * (1.0 - ext);
}
override sea_material: u32 = 0u; // 0 water, 1 rain or bloom
@vertex
fn vs_sea(@builtin(vertex_index) vid: u32, @builtin(instance_index) pid: u32) -> SurfaceVertex {
  var v = patch_sample(vid, tile_ids[2048u + pid], true);
  let j = u32(cam.home);
  if (worlds.lava_flag[j] > 0.5) { return v; }
  let n = normalize(v.radial);
  let p = n * worlds.radius[j];
  v.domain = sea_drift(p);
  v.lighting.y = solar(j, n, cam.sun);
  if (cam.submerged >= 1.0) { return v; }
  // Reuse the bed cavity channel for cloud shadow.
  v.normal.w = cloud_shadow(p, j);
  // Integrate the broad solar cone per vertex.
  let dist = length(v.p);
  let projected = dist * dist / max(0.000001, max(0.025 * dist, abs(dot(n, v.p))));
  let rough = smoothstep(0.0003, 0.0095, projected * 2.36 / (cam.focal * cam.view_h));
  let far = distant_visibility(vid, tile_ids[2048u + pid], dist);
  v.lighting.z = mix(sea_visibility(v, n, rough), far, smoothstep(6.0, 12.0, dist));
  if (worlds.weather_kind[j] == 1u || worlds.weather_kind[j] == 6u) {
    v.lighting.x = rain_front(wet_cell(j, n)) * worlds.weather_intensity[j];
  }
  return v;
}
@vertex
fn vs_reflect(@builtin(vertex_index) vid: u32, @builtin(instance_index) pid: u32) -> SurfaceVertex {
  var r = patch_sample(vid, tile_ids[3072u + pid], false);
  r.clip = project(r.p - 2.0 * cam.normal * (dot(r.p, cam.normal) + cam.height));
  r.clip *= vec4f(MIRROR_SCALE, MIRROR_SCALE, 1.0, 1.0);
  return r;
}
@fragment
fn fs_reflect(in: SurfaceVertex) -> @location(0) vec4f {
  if (in.elevation <= 0.0) { discard; }
  let j = u32(cam.home);
  let n = normalize(in.radial);
  let wn = normalize(in.normal.xyz);
  let slope = 1.0 - saturate(dot(n, wn));
  let foot = length(fwidth(n)) * worlds.radius[j];
  let geo = regional(j, n, in.elevation, slope, in.normal.w, foot);
  let sun = saturate(dot(wn, cam.sun)) * visibility(in.p, wn, in.clip.xy, 1.0);
  let sky = sky_fill(j, n, in.elevation) * saturate(in.normal.w);
  let lit = geo.color * (1.0 - 0.46 * geo.wet) * (sky + sun_key(n) * sun * 0.74);
  return vec4f(aerial_air(lit, normalize(in.p), length(in.p)), 1.0);
}
// Include the same limb-darkened stellar discs before cloud extinction.
fn sea_sky(j: u32, n: vec3f, ray: vec3f) -> vec3f {
  let up = max(0.0, dot(n, ray));
  let path = sky_path(ray);
  var c = sky_dome(ray, path);
  for (var i = 0u; i < u32(system_state.star_count); i++) {
    let star = 24u + i;
    let source = worlds.pos[star] - worlds.pos[j] - n * worlds.radius[j];
    let d = length(source);
    let arc = worlds.radius[star] / d;
    let offset = length(ray - source / d);
    let blur = 0.00614;
    if (offset >= arc + blur) { continue; }
    let disc = 1.0 - smoothstep(arc - blur, arc + blur, offset);
    let mu = sqrt(saturate(1.0 - (offset * offset) / (arc * arc)));
    let light = beam(j, n, ray, 0.0) * stellar_tint(star) * select(cam.sun_visible, cam.companion_visible, i == 1u);
    c += light * ((0.4 + 0.6 * mu) * 5.2 * disc);
  }
  let pole = worlds.pole[j];
  let cos_a = dot(ray, pole);
  let travel = -dot(n, pole) * sign(cos_a) / max(abs(cos_a), 0.0001);
  if (travel > 0.0 && worlds.density[j] > 0.0) {
    let q = n + travel * ray;
    let ice = density(j, length(q)) * umbra(j, q, cam.sun);
    c = mix(c, worlds.ring_tint[j] * 0.94, ice * smoothstep(0.04, 0.37, up));
  }
  if (worlds.cloud_cover[j] <= 0.02 || up <= 0.0) { return c; }
  let volume = short_column(j, n, ray, 0.0, 1.0, true, vec4f(1.0));
  let cloud = volume.light;
  let background = c * (1.0 - cloud.a);
  if (cloud.a <= 0.0 || !has_air(j)) { return background + cloud.rgb; }
  // Recover the off-screen path to the cloud centroid from both LUT endpoints.
  let r = worlds.radius[j];
  let h = volume.altitude;
  let edge = horizon_mu(j, h);
  let radius = r / (r + h);
  let mu = sqrt(saturate(1.0 - radius * radius * (1.0 - up * up)));
  let uv = sqrt(vec2f((mu - edge) / (1.0 - edge), h / 32.0));
  let sea = textureSampleLevel(transmittance, linear_smp, vec2f(sqrt(up), 0.0), 0.0).rgb;
  let high = textureSampleLevel(transmittance, linear_smp, uv, 0.0).rgb;
  let through = saturate(sea / max(vec3f(1e-6), high));
  let fraction = (1.0 - through) / max(vec3f(1e-6), 1.0 - sea);
  return background + cloud.rgb * through + path.rgb * fraction * cloud.a;
}
// Cache the upper hemisphere for off-screen refraction. Wrap azimuth and clamp elevation.
@group(0) @binding(49) var water_sky: texture_2d<f32>;
@group(0) @binding(51) var hemisphere_smp: sampler;
@fragment
fn fs_water_sky(in: Screen) -> @location(0) vec4f {
  let uv = in.q * vec2f(0.5 / cam.aspect, -0.5) + 0.5;
  let phi = TAU * uv.x;
  let a = 0.25 * TAU * uv.y;
  let horiz = cam.tangent * cos(phi) + cross(cam.tangent, cam.normal) * sin(phi);
  let ray = cam.normal * sin(a) + horiz * cos(a);
  return vec4f(sea_sky(u32(cam.home), cam.normal, ray), 1.0);
}
fn reflected_sky(ray: vec3f, lod: f32) -> vec3f {
  let phi = atan2(dot(cross(cam.tangent, cam.normal), ray), dot(cam.tangent, ray));
  let y = asin(saturate(dot(ray, cam.normal))) * (4.0 / TAU);
  return textureSampleLevel(water_sky, hemisphere_smp, vec2f(phi / TAU, y), lod).rgb;
}
// Trace the reflected ray independently of camera depth.
@fragment
fn fs_mirror_sky(in: Screen) -> @location(0) vec4f {
  let ray = reflect(sight(in.q / MIRROR_SCALE), cam.normal);
  return vec4f(reflected_sky(ray, 0.0), 1.0);
}
// Rationalise radial height to preserve small offsets.
fn sea_offset(p: vec3f, n: vec3f, radius: f32) -> vec3f {
  let eye = (cam.normal - cam.shadow_anchor + cam.remainder) * radius + cam.normal * cam.height;
  let local = p + eye;
  let rise = dot(local, cam.shadow_anchor) + 0.5 * dot(local, local) / radius;
  return local - n * rise;
}
fn waves(p: vec3f, origin: vec3f, n: vec3f, footprint: f32) -> OceanSample {
  // Even the longest band is fully filtered at this footprint.
  if (footprint >= 18.0 * 1.420 / 256.0) { return OceanSample(); }
  // Reconstruct the normal once for all three bands.
  let q = p * XYZ;
  let base = origin * XYZ;
  let weights = wave_weights(n);
  let swell = projected_fft(q, base, weights, 1.420, footprint, ocean_c0);
  let wind = projected_fft(q, base, weights, 0.1873, footprint * 1.16, ocean_c1);
  let chop = projected_fft(q, base, weights, 0.0231, footprint * 1.38, ocean_c2);
  let dy = swell.dy + wind.dy + chop.dy;
  let g = XYZ * (swell.grad * 0.78 + wind.grad * 0.64 + chop.grad * 0.52);
  let foam = saturate(swell.foam + wind.foam * 0.81 + chop.foam * 0.45);
  return OceanSample(dy, g - n * dot(g, n), foam);
}
// Only wet rays inside Snell’s window transmit sky light.
@fragment
fn fs_window(in: SurfaceVertex) -> @location(0) vec4f {
  let j = u32(cam.home);
  let n = normalize(in.radial);
  let p = n * worlds.radius[j];
  let ray = normalize(in.p);
  let dist = length(in.p);
  let foot = 2.0 * dist / (cam.focal * cam.view_h * sqrt(max(0.04, abs(dot(n, ray)))));
  let wet = immersion(ray);
  if (wet <= 0.0 || (dist < 0.0018 && dot(ray, n) < 0.0)) { discard; }
  let radius = worlds.radius[j];
  let wave = waves(sea_offset(in.p, n, radius) + in.domain, cam.shadow_anchor * radius, n, foot);
  let wn = normalize(n - wave.grad);
  let ci = saturate(dot(ray, wn));
  let sin2 = 1.0 - ci * ci;
  let k_g = 1.0 - 1.333 * 1.333 * sin2;
  let reflected = reflect(ray, wn);
  var color = underwater_bg(reflected) * (0.72 + 0.65 * saturate(wave.dy * 0.4 + 0.5));
  // In the shallows the underside mirrors the local bed tangent.
  let depth = max(0.0, -in.elevation);
  if (k_g < 0.068 && depth < 0.077) {
    let bed = normalize(in.normal.xyz);
    let facing = dot(-reflected, bed);
    let path = depth * saturate(dot(bed, n)) / max(0.15, facing);
    let hit = p + reflected * path;
    let caustics = 0.43 + 0.98 * caustic_light(hit + transmitted_sun(n) * depth, depth, foot);
    let light = visibility(in.p, n, in.clip.xy, cam.sun_visible) * saturate(dot(bed, transmitted_sun(n))) * smoothstep(-0.07, 0.16, dot(n, cam.sun));
    let sand = vec3f(0.83, 0.68, 0.42) * caustics * light;
    let visibility = smoothstep(0.0, 0.23, facing) * (1.0 - smoothstep(0.012, 0.077, depth));
    color = mix(color, sand, visibility * exp(-path / worlds.clarity[j] * vec3f(31.0, 19.0, 14.0)));
  }
  if (k_g > -0.052) {
    let ct = sqrt(max(0.0, k_g));
    let refr = normalize(1.333 * (ray - wn * ci) + wn * ct);
    let sky = reflected_sky(refr, 0.0);
    let k_r = 1.0 - 1.326 * 1.326 * sin2;
    let k_b = 1.0 - 1.344 * 1.344 * sin2;
    let win_rgb = smoothstep(vec3f(-0.025), vec3f(0.068), vec3f(k_r, k_g, k_b))
      * (1.0 - (0.02 + 0.98 * pow(1.0 - ct, 5.0)));
    color = mix(color, sky, win_rgb);
  }
  let grazing = smoothstep(0.0, 0.22, dot(ray, n));
  return vec4f(water_column(mix(underwater_bg(ray), color, grazing), ray, dist) * wet, wet);
}
// Integrate the glint cone across the ridge silhouette to soften the shadow boundary.
fn sea_visibility(in: SurfaceVertex, n: vec3f, rough: f32) -> f32 {
  if (cam.height >= 12.0) { return 1.0; }
  let q = light_space(in.p + n * (8.0 / cam.shadow_size));
  let arc = worlds.radius[24] / max(1.0, length(worlds.pos[cam.home]));
  let fetch = smoothstep(0.0, 0.16, -in.elevation);
  let cone = (arc + mix(0.063, 0.137, rough)) * (0.47 + 3.18 * fetch);
  return ridge_visibility(q, cone, 0.0001, 9u);
}
fn ridge_visibility(q: vec3f, cone: f32, bias: f32, taps: u32) -> f32 {
  let weight = shadow_weight(q) * (1.0 - smoothstep(6.0, 12.0, cam.height));
  if (weight <= 0.0) { return 1.0; }
  let uv = vec2f(0.5, -0.5) * q.xy + 0.5;
  let radius = 0.5 * cone / TERRAIN_SPAN;
  // Test the outer annulus first to skip the interior in uniform light.
  let edge_x = vec2f(0.92 * radius.x, 0.0);
  let edge_y = vec2f(0.0, 0.92 * radius.y);
  let z = q.z - bias;
  let outer = textureSampleCompareLevel(shade_map, shade_test, uv + edge_x, z)
    + textureSampleCompareLevel(shade_map, shade_test, uv - edge_x, z)
    + textureSampleCompareLevel(shade_map, shade_test, uv + edge_y, z)
    + textureSampleCompareLevel(shade_map, shade_test, uv - edge_y, z);
  if (outer == 4.0 || outer == 0.0) { return mix(1.0, outer * 0.25, weight); }
  var axis = vec2f(0.8, 0.6);
  var light = outer;
  for (var i = 0u; i < taps - 4u; i++) {
    let delta = radius * axis * sqrt((f32(i) + 0.5) / f32(taps));
    light += textureSampleCompareLevel(shade_map, shade_test, uv + delta, z);
    axis = mat2x2f(-0.737369, 0.675490, -0.675490, -0.737369) * axis;
  }
  return mix(1.0, light / f32(taps), weight);
}
// Differentiate each travelling crest in split coordinates to preserve phase.
fn rain_slope(offset: vec2f, origin: vec2f, n: vec3f, foot: f32, key: u32) -> vec3f {
  let local = offset + fract(origin);
  let base = floor(origin);
  let row = floor(local.y) + base.y;
  let p = local + vec2f(fract(row * 0.618034), 0.0);
  let id = vec2u(vec2i(floor(p) + base));
  let seed = _hull_hash_u32(key ^ id.x ^ (65537u * id.y));
  let cycle = cam.time * (1.13 + 0.0041 * f32(seed & 255u)) + f32(seed >> 16u) / 65536.0;
  let hit = _hull_hash_u32(seed + 73856093u * u32(floor(cycle)));
  let force = f32(hit >> 24u) / 255.0;
  let age = fract(cycle) / (0.82 + 0.18 * force);
  if (age >= 1.0) { return vec3f(0.0); }
  let reach = 0.26 + 0.162 * force;
  let jitter = vec2f(vec2u(hit, hit >> 8u) & vec2u(255u)) / 255.0 - 0.5;
  let delta = fract(p) - 0.5 - (0.93 - 2.0 * reach) * jitter;
  let outward = vec3f(delta, -dot(delta, n.xy) / n.z);
  let distance = length(outward);
  let r = reach * age * (1.47 - 0.47 * age);
  // Keep the slope peaks at ±width / 3 more than one pixel apart.
  let width = sqrt(0.046 * 0.046 + 4.0 * foot * foot);
  let gap = 0.025 + 0.25 * r;
  let front = distance - r;
  if (front > width || front < -2.0 * gap - width) { return vec3f(0.0); }
  let phase = (vec3f(front) + gap * vec3f(0.0, 1.0, 2.0)) / width;
  let kernel = max(vec3f(0.0), 1.0 - abs(phase));
  let slope = dot(phase * kernel * kernel, vec3f(-1.0, -0.66, -0.33));
  let decay = smoothstep(0.0, 0.095, age) * (1.0 - smoothstep(0.14, 1.0, age));
  return outward * (slope * decay * (0.74 + 0.96 * force) * (0.046 / width) / max(width, distance));
}
// The nearest dry crest owns depth for atmosphere and spray.
struct SeaDepth {
  @builtin(position) @invariant clip: vec4f,
  @location(0) p: vec3f,
  @location(1) radial: vec3f,
}
@vertex
fn vs_sea_depth(@builtin(vertex_index) vid: u32, @builtin(instance_index) pid: u32) -> SeaDepth {
  let v = patch_sample(vid, tile_ids[2048u + pid], true);
  return SeaDepth(v.clip, v.p, v.radial);
}
@fragment
fn fs_sea_depth(in: SeaDepth) -> @location(0) vec4f {
  if (cam.submerged > 0.0 && immersion(normalize(in.p)) >= 0.99) { discard; }
  if ((cam.height > 0.003 || length(in.p) < 0.0018) && dot(in.p, in.radial) > 0.0) { discard; }
  return vec4f(0.0);
}
@fragment
fn fs_lava(in: SurfaceVertex) -> @location(0) vec4f {
  let p = normalize(in.radial) * worlds.radius[cam.home];
  let foot = length(fwidth(p));
  let field = geology(p, rand_key(worlds.key[cam.home], 103u), foot);
  let c = lava_crust(field, in.elevation, foot).rgb;
  let alpha = (1.0 - orbital_blend()) * smoothstep(0.0, 0.007 + 0.86 * fwidth(in.elevation), -in.elevation);
  return vec4f(aerial_air(c, normalize(in.p), length(in.p)) * alpha, alpha);
}
// Positive depth is wet. Runup carries bubbles onto exposed stone.
fn breaker(p: vec3f, depth: f32, crest: f32, foot: f32, aa: f32) -> f32 {
  let lod = log2(max(0.00001, foot) * f32(textureDimensions(cells).x));
  let t = cam.time;
  let swell = textureSampleLevel(cells, wrap_smp, p * 25.3 + vec3f(0.022, -0.019, 0.017) * t, lod + 4.66);
  let fw = 1.0 - smoothstep(0.004, 0.009, foot);
  var flecks = vec4f(0.5);
  if (fw > 0.0) { flecks = mix(vec4f(0.5), textureSampleLevel(cells, wrap_smp, p * 481.0 + 0.61 * swell.arg - 0.19 * t, lod + 8.91), fw); }
  let phase = depth * 1120.0 + 12.2 * swell.a + 5.6 * swell.r - 2.33 * t;
  let pulse = sin(phase) * (1.0 - smoothstep(0.001, 0.007, aa));
  let wash = max(0.00015, 0.00022 + 0.00069 * swell.a + 0.00028 * pulse + 0.00027 * flecks.a);
  let retreat = smoothstep(-wash - aa, -0.28 * wash + aa, depth);
  let beach = 1.0 - smoothstep(0.0, 0.011 + 0.008 * crest + aa, depth);
  let front = smoothstep(0.48, 0.91, beach * (0.28 + 0.38 * swell.r + 0.53 * swell.a + 0.32 * pulse + 0.4 * crest));
  let lace = 1.0 - smoothstep(0.06, 0.46, flecks.g);
  let bubbles = saturate(0.29 * lace + 0.84 * flecks.a + 0.27 * (flecks.r - 0.5));
  return smoothstep(0.27, 0.68, swell.a + 0.23 * pulse) * exp(-max(depth, 0.0) * 174.0) * retreat * (beach * bubbles * (0.27 + 0.52 * swell.r) + front * (0.26 + 0.6 * bubbles));
}
fn froth(methane: bool, top: f32, sun: vec3f) -> vec3f {
  let tint = select(vec3f(0.76, 0.93, 0.96), vec3f(0.86, 0.74, 0.48), methane);
  return tint * (0.035 + top * 0.22 + sun * 0.83);
}
@fragment
fn fs_sea(in: SurfaceVertex) -> @location(0) vec4f {
  let j = u32(cam.home);
  let radius = worlds.radius[j];
  let ray = normalize(in.p);
  let n = normalize(in.radial);
  let dist = length(in.p);
  let sun = cam.sun;
  let p = n * radius;
  let depth = max(0.0, -in.elevation);
  let coast_aa = fwidth(in.elevation);
  let major = max(length(dpdx(in.p)), length(dpdy(in.p)));
  let foot = 2.0 * dist / (cam.focal * cam.view_h);
  let incidence = max(0.025, abs(dot(n, ray)));
  let far = orbital_blend();
  let dry = 1.0 - immersion(ray);
  if (dry <= 0.0) { return vec4f(0.0); }
  // Clamp the triangle footprint to the projected pixel cone at grazing angles.
  let projected = foot / incidence;
  let wave_foot = max(projected, min(major, 1.24 * projected)) * 1.18 + 0.00032 * in.lighting.x;
  let offset = sea_offset(in.p, n, radius);
  let origin = cam.shadow_anchor * radius;
  let wave = waves(offset + in.domain, origin, n, wave_foot);
  let fft_dy = wave.dy;
  let fft_foam = wave.foam;
  var gradient = wave.grad;
  let rain = worlds.weather_kind[j] == 1u || worlds.weather_kind[j] == 6u;
  let shower = select(0.0, saturate(in.lighting.x), rain && sea_material == 1u);
  // Rain slope variance broadens both crest heights and reflections.
  let storm = select(0.0, smoothstep(0.18, 0.68, max(shower, select(0.0, worlds.weather_intensity[j] * worlds.cloud_cover[j], rain))), worlds.liquid[j] != 3u);
  gradient *= select(1.0 + 0.85 * storm, 0.67, worlds.liquid[j] == 3u);
  let rain_rms = sqrt(shower);
  let drop_foot = foot * 691.0 / sqrt(incidence);
  if (shower > 0.0 && drop_foot < 0.156) {
    // Use the least foreshortened projection, cross-fading at ties.
    let w = n * XYZ;
    let a = abs(w);
    let best = max(max(a.x, a.y), a.z);
    let blend = normalize(smoothstep(vec3f(best - 0.16), vec3f(best), a));
    let q = (offset * XYZ) * 691.0;
    let base = (origin * XYZ) * 691.0;
    let key = worlds.key[j];
    var slope = vec3f(0.0);
    if (blend.z > 0.0) { slope += blend.z * rain_slope(q.xy, base.xy, w, drop_foot, key); }
    if (blend.x > 0.0) { slope += blend.x * rain_slope(q.yz, base.yz, w.yzx, drop_foot, key ^ 541u).zxy; }
    if (blend.y > 0.0) { slope += blend.y * rain_slope(q.zx, base.zx, w.zxy, drop_foot, key ^ 617u).yzx; }
    if (drop_foot < 0.072) {
      let fine_w = 1.0 - smoothstep(0.042, 0.072, drop_foot);
      if (blend.z > 0.0) { slope += blend.z * fine_w * rain_slope(q.xy * 1.67, base.xy * 1.67, w, drop_foot * 1.67, key ^ 311u); }
      if (blend.x > 0.0) { slope += blend.x * fine_w * rain_slope(q.yz * 1.67, base.yz * 1.67, w.yzx, drop_foot * 1.67, key ^ 337u).zxy; }
      if (blend.y > 0.0) { slope += blend.y * fine_w * rain_slope(q.zx * 1.67, base.zx * 1.67, w.zxy, drop_foot * 1.67, key ^ 353u).yzx; }
    }
    gradient += XYZ * slope * (1.21 * rain_rms * (1.0 - smoothstep(0.077, 0.156, drop_foot)));
  }
  let wn = normalize(n - gradient);
  let liq = worlds.liquid[j];
  let top = smoothstep(-0.07, 0.18, dot(n, sun));
  let day = sun_key(n) / (2.6 * system_state.power);
  let rough_k = smoothstep(0.0003, 0.0095, wave_foot);
  let cloud = in.normal.w;
  let irradiance = top * in.lighting.y * cloud;
  let lit = irradiance * in.lighting.z;
  let refl = reflect(ray, wn);
  let fresnel_base = select(0.021, 0.055, liq == 3u);
  // Filter grazing directions too, or a single reflected cliff row spans the sea.
  let grazing = 1.0 - smoothstep(0.04, 0.53 + 0.22 * rain_rms, incidence);
  let cone = grazing * (0.31 + 0.14 * rain_rms);
  // Match the Fresnel term to the filtered cone.
  let cosine = mix(saturate(dot(wn, -ray)), incidence, cone);
  let fresnel = fresnel_base + (0.94 - fresnel_base) * pow(1.0 - cosine, 5.0);
  let mirror_ray = mix(refl, reflect(ray, n), cone);
  let mirror = project(reflect(mirror_ray, cam.normal));
  let uv = mirror.xy * vec2f(0.5, -0.5) * MIRROR_SCALE / max(0.01, mirror.w) + 0.5;
  let border = min(uv, 1.0 - uv);
  let fringe = smoothstep(0.0, 0.044, min(border.x, border.y));
  // Keep actual shore reflections up to the dry side of the contact line.
  let weight = fringe * (1.0 - smoothstep(2.0, 9.0, cam.height));
  var reflected = vec3f(0.0);
  if (weight < 1.0) {
    // Transport the local horizon to the lookup frame instead of stretching a single row.
    let axis = normalize(n + cam.normal);
    let sky_ray = reflect(reflect(normalize(mirror_ray), axis), cam.normal);
    reflected = reflected_sky(sky_ray, rough_k * (1.71 + 0.94 * grazing));
  }
  if (weight > 0.0) {
    // Unresolved capillary slopes widen the cone across ridge silhouettes.
    let spray = 0.0016 + 0.006 * rain_rms + grazing * 0.012;
    let spread = spray + rough_k * 0.041;
    let filter_width = 1.0 + f32(textureDimensions(mirror_map).y) * spread * MIRROR_SCALE;
    let hills = textureSampleLevel(mirror_map, linear_smp, uv, log2(filter_width));
    reflected = mix(reflected, hills.rgb, weight);
  }
  // Broaden the solar lobe as the pixel footprint covers more wave facets.
  let exp_hi = mix(186.0, 28.0, rough_k);
  let half_v = normalize(sun - ray);
  let ndh = saturate(dot(wn, half_v));
  let spec = pow(ndh, exp_hi) * mix(1.12, 0.32, rough_k) * lit
    + pow(ndh, 37.0) * 0.24 * lit;
  var spec2 = vec3f(0.0);
  if (system_state.star_count >= 2 && system_state.power2 > 0.01) {
    let h2 = normalize(cam.sun2 - ray);
    let ndh2 = saturate(dot(wn, h2));
    spec2 = beam(j, n, cam.sun2, 0.0) * system_state.light2 * (pow(ndh2, mix(180.0, 22.0, rough_k)) * mix(1.09, 0.23, rough_k) + pow(ndh2, 28.0) * 0.16) * system_state.power2 * cloud * in.lighting.z;
  }
  let crest = saturate(fft_dy * 0.72 + 0.09) * pow(saturate(dot(ray, sun) * 0.5 + 0.5), 3.0);
  let path = depth / (worlds.clarity[j] * sqrt(max(0.01, 1.0 - 0.5625 * (1.0 - dot(wn, ray) * dot(wn, ray)))));
  let methane = liq == 3u;
  let lagoon = ocean_color(j, 0.0, 0.0);
  let water = ocean_color(j, path * worlds.clarity[j], 0.0);
  let sss_tint = select(lagoon * vec3f(0.47, 1.12, 1.27), vec3f(0.95, 0.62, 0.18), liq == 3u);
  // Tilted facets change transmission and mask adjacent troughs.
  let facet = dot(wn - n, sun);
  let diffuse = 0.32 + 0.34 * irradiance + lit * (0.59 + 0.74 * facet);
  var scatter_c = water * diffuse + sss_tint * crest * 0.28 * lit;
  let eye = (cam.normal - cam.shadow_anchor + cam.remainder) * radius + cam.normal * cam.height;
  let rise = dot(in.p + eye - offset, n);
  let runup = mix(rise, fft_dy * 0.001, smoothstep(0.04, 0.21, dist)) - in.elevation;
  var surf = 0.0;
  if (depth < 0.084) {
    // Refract to the bed tangent before sampling stones.
    let bed = normalize(in.normal.xyz);
    let underwater = refract(ray, wn, 0.75);
    let d = max(0.0, runup) * saturate(dot(bed, n)) / max(0.14, dot(-underwater, bed));
    let hit = p + underwater * d;
    let lod = log2(max(0.00001, wave_foot) * f32(textureDimensions(cells).x));
    let gravel = textureSampleLevel(cells, wrap_smp, hit * 8.9, lod + 3.15);
    let gw = 1.0 - smoothstep(0.006, 0.012, wave_foot);
    var grit = vec4f(0.5);
    if (gw > 0.0) { grit = mix(vec4f(0.5), textureSampleLevel(cells, wrap_smp, hit * 49.0 + 0.17 * gravel.arg, lod + 5.61), gw); }
    let stone = smoothstep(0.16, 0.83, gravel.b + 0.23 * (grit.r - 0.5));
    let sand = mix(worlds.accent[j], worlds.rock_lo[j], stone * 0.94);
    let bed_color = sand * (0.61 + 0.43 * grit.a + 0.25 * gravel.g);
    let caustics = caustic_light(hit + transmitted_sun(n) * depth, depth, wave_foot);
    let direct = day * lit * (0.74 + 2.72 * caustics) * saturate(dot(bed, transmitted_sun(n)));
    let bottom = bed_color * (sky_fill(j, n, 0.0) + direct);
    let through = exp(-d * vec3f(79.0, 49.0, 37.0) / worlds.clarity[j]);
    scatter_c = mix(scatter_c, bottom, through * (1.0 - smoothstep(0.038, 0.084, depth)));
    if (runup < 0.022) {
      surf = breaker(p, runup, fft_foam, wave_foot, coast_aa);
    }
  }
  let sky_luma = dot(reflected, vec3f(0.213, 0.715, 0.072));
  let slate = mix(worlds.water_deep[j], worlds.haze[j] * 0.26, 0.45) * max(sky_luma, 0.07);
  scatter_c = mix(scatter_c, slate, storm * 0.48);
  if (methane) { scatter_c = vec3f(0.021, 0.012, 0.006) * sky_luma; }
  let escape = smoothstep(-0.04, 0.17 + 0.085 * shower, dot(mirror_ray, n));
  let storm_refl = mix(vec3f(0.64), worlds.haze[j] * 0.85 + vec3f(0.22), 0.5) * max(sky_luma, 0.04);
  let reflection = mix(reflected, storm_refl, storm * 0.42);
  var sea = mix(scatter_c, reflection, fresnel * (0.37 + 0.63 * escape));
  sea += (day * spec * system_state.power + spec2) * (1.0 - 0.55 * storm);
  let foam_aa = 1.0 - smoothstep(0.22, 0.82, rough_k);
  let whitecaps = smoothstep(0.26, 0.78, fft_foam + 0.24 * storm * saturate(fft_dy * 0.35 + length(gradient) * 0.38))
    * select(0.68, 0.29, liq == 3u) * foam_aa;
  var spray = 0.0;
  if (storm > 0.0 && foam_aa > 0.0) {
    let wind = vec3f(0.027, -0.009, 0.021) * cam.time;
    let spray_scale = vec3f(0.54, 1.23, 1.65);
    let streaks = textureSampleLevel(cells, wrap_smp, (offset - wind) * spray_scale + fract(origin * spray_scale), log2(max(1.0, wave_foot * 210.0)));
    let ridge = fft_dy * 0.28 + length(gradient) * 0.52 + fft_foam;
    spray = 0.48 * storm * smoothstep(0.18, 0.56, ridge) * smoothstep(0.58, 0.88, streaks.a + 0.37 * streaks.r) * foam_aa;
  }
  let foam = saturate(surf * select(1.0, 0.35, methane) + whitecaps + spray);
  let storm_foam = mix(vec3f(0.8), worlds.haze[j] * 0.45 + vec3f(0.55), 0.4) * (0.19 + sky_luma);
  sea = mix(sea, mix(froth(methane, top, day * lit), storm_foam, storm), foam);
  if (sea_material == 1u && worlds.has_reef[j] != 0u && worlds.biolum_strength[j] > 0.08) {
    let bloom = (0.092 + 0.36 * exp(-path * 21.0) + 0.83 * foam + 0.26 * crest) * (1.0 - 0.82 * top);
    sea += worlds.biolum[j] * (0.32 * bloom * worlds.biolum_strength[j] * (1.0 - fresnel));
  }
  let coverage = smoothstep(-0.00025, 0.0019 + coast_aa, runup);
  let alpha = (1.0 - (1.0 - coverage) * (1.0 - foam)) * (1.0 - far) * dry;
  return vec4f(aerial_air(sea, ray, dist) * alpha, alpha);
}
