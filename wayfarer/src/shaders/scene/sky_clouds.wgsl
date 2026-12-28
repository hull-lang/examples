// Atmospheric scattering, polar auroras and depth-aware cloud layers
// Only the current planet owns the four LUTs. For another disc in the
// same sky, integrate its own column analytically. The slant factor goes
// from secant at zenith to the spherical half-chord sqrt(pi R / 2H).
struct GasColumn {
  rayleigh: vec3f,
  mie: vec3f,
  extinction: vec3f,
}
fn slant_column(j: u32, cosine: f32, h: f32) -> GasColumn {
  let hr = worlds.air_scale_km[j];
  let hm = worlds.haze_scale_km[j];
  let mu = max(0.0, cosine);
  let curvature = 0.63662 / (worlds.radius[j] + h);
  let mass = inverseSqrt(mu * mu + curvature * hr);
  let haze = inverseSqrt(mu * mu + curvature * hm);
  let ray = worlds.rayleigh_tau[j] * (mass * exp(-h / hr));
  let aerosol = worlds.aerosol_tau[j] * haze * exp(-h / hm);
  let z = (h / hr - 2.45) * 0.63;
  let tail = 0.5 * pow(saturate(1.0 - abs(z)), 2.0);
  let ozone = worlds.absorber_tau[j] * (mass * select(1.0 - tail, tail, z >= 0.0));
  let soot = mix(1.0, 0.26, worlds.lava_flag[j]);
  let mie_tint = mix(0.58 + 0.41 * worlds.haze[j], vec3f(0.78, 0.34, 0.16), 0.75 * worlds.lava_flag[j]);
  return GasColumn(ray, aerosol * soot * mie_tint, ray + aerosol + ozone);
}
fn distant_air(j: u32, n: vec3f, ray: vec3f, h: f32, background: vec3f) -> vec3f {
  if (!has_air(j)) { return background; }
  let column = slant_column(j, dot(n, -ray), h);
  let through = exp(-column.extinction);
  var light = vec3f(0.0);
  for (var k = 0u; k < u32(system_state.star_count); k++) {
    let sun = star_direction(j, n, h, k);
    let mu = dot(n, sun);
    let tau = slant_column(j, mu, h).extinction;
    let day = smoothstep(-0.13, 0.104, mu);
    let angle = dot(ray, sun);
    let molecular = column.rayleigh * (0.75 * (1.0 + angle * angle));
    let particles = column.mie * phase_hg(angle, 0.78);
    light += (molecular + particles) * irradiance(j, k) * exp(-0.5 * tau) * day;
  }
  let scatter_light = light * (4.6 / (4.0 * 3.14159265)) / max(column.extinction, vec3f(1e-7));
  return background * through + scatter_light * (1.0 - through);
}
fn has_air(j: u32) -> bool {
  return j < 24u && worlds.pressure_bar[j] > 0.003;
}
fn horizon_mu(j: u32, h: f32) -> f32 {
  let r = worlds.radius[j];
  return -sqrt(h * (2.0 * r + h)) / (r + h);
}
// Inverse of the two horizon mappings used by atmosphere.wgsl. The
// home LUTs never describe a second planet in the same frame.
fn beam(j: u32, n: vec3f, sun: vec3f, altitude: f32) -> vec3f {
  let h = max(0.0, altitude);
  let mu = dot(n, sun);
  let edge = horizon_mu(j, h);
  let penumbra = select(0.006, 0.066, worlds.climate[j] == 5u);
  let disc = smoothstep(edge - penumbra, edge + penumbra, mu);
  if (!has_air(j)) { return vec3f(disc); }
  let top = select(32.0, 72.0, worlds.climate[j] == 7u);
  if (j == u32(cam.home)) {
    let uv = sqrt(max(vec2f(0.0), vec2f((mu - edge) / (1.0 - edge), h / top)));
    return textureSampleLevel(transmittance, linear_smp, uv, 0.0).rgb * disc;
  }
  return disc * exp(-slant_column(j, mu, h).extinction);
}
fn sky_path(ray: vec3f) -> vec4f {
  let j = u32(cam.home);
  if (!has_air(j)) { return vec4f(0, 0, 0, 1); }
  let h = max(0.0, cam.height);
  let edge = horizon_mu(j, h);
  let d = dot(cam.normal, ray) - edge;
  let side = sign(d);
  let y = 0.5 + 0.5 * side * sqrt(abs(d) / max(1e-6, 1.0 - side * edge));
  let phi = atan2(dot(cross(cam.tangent, cam.normal), ray), dot(cam.tangent, ray));
  let uv = vec2f(phi / TAU, clamp(y, 0.5 / 108.0, 107.5 / 108.0));
  let path = textureSampleLevel(sky_lut, wrap_smp, uv, 0.0);
  // Use the tangent altitude on both sides of the projected silhouette.
  // The same column attenuates the ground, stars and background dust.
  if (h > 32.0 && worlds.climate[j] != 7u && dot(cam.normal, ray) < 0.0) {
    let r = worlds.radius[j];
    let tangent = cam.normal - ray * dot(cam.normal, ray);
    let height = length(tangent) * (r + h) - r;
    let scale = worlds.air_scale_km[j];
    let hi_h = max(0.0, height) / (1.15 * scale);
    let lo_h = min(0.0, height) / (1.4 * scale);
    let edge_light = exp(-0.5 * (hi_h * hi_h + lo_h * lo_h)) * smoothstep(-2.0 * scale, 0.35 * scale, height);
    let mu = dot(tangent, cam.sun) / max(0.001, length(tangent));
    let sunset = mix(vec3f(1.06, 0.28, 0.068), 1.48 * worlds.air[j], smoothstep(-0.055, 0.23, mu));
    let haze = smoothstep(32.0, 96.0, h) * edge_light * smoothstep(-0.21, 0.12, mu);
    return vec4f(mix(path.rgb, sunset, 0.14 * haze), path.a * (1.0 - 0.18 * haze));
  }
  return path;
}
fn stellar_path(ray: vec3f) -> vec3f {
  let j = u32(cam.home);
  if (!has_air(j)) { return vec3f(1.0); }
  let overhead = beam(j, cam.normal, ray, cam.height);
  return mix(overhead, vec3f(sky_path(ray).a), smoothstep(18.0, 32.0, cam.height));
}
fn scatter(ray: vec3f, background: vec3f) -> vec3f {
  let path = sky_path(ray);
  return path.rgb + background * path.a;
}
fn aerial_path(ray: vec3f, distance: f32) -> vec4f {
  if (!has_air(u32(cam.home))) { return vec4f(0, 0, 0, 1); }
  let h = max(0.0, cam.height);
  let orbit = smoothstep(28.0, 64.0, h);
  var full = vec4f(0.0);
  if (orbit > 0.0) { full = sky_path(ray); }
  if (orbit >= 1.0) { return full; }
  let clip = project(ray);
  let uv = 0.5 + vec2f(0.5, -0.5) * clip.xy / max(1e-5, clip.w);
  let z = (sqrt(distance / (160.0 + h)) * 31.0 + 0.5) / 32.0;
  let path = textureSampleLevel(aerial_lut, linear_smp, vec3f(uv, z), 0.0);
  return mix(path, full, orbit);
}
fn aerial_air(c: vec3f, ray: vec3f, distance: f32) -> vec3f {
  let path = aerial_path(ray, distance);
  return c * path.a + path.rgb;
}
fn diffuse_column(j: u32, n: vec3f, h: f32) -> vec3f {
  let v = sqrt(h / select(32.0, 72.0, worlds.climate[j] == 7u));
  var light = vec3f(0.0);
  for (var k = 0u; k < u32(system_state.star_count); k++) {
    let mu = dot(n, star_direction(j, n, h, k));
    let uv = vec2f(0.5 + 0.5 * mu, v);
    light += textureSampleLevel(multiple, linear_smp, uv, 0.0).rgb * irradiance(j, k) * 4.14;
  }
  return light;
}
// Integrate the diffuse dome at three elevations. The two oblique
// samples straddle the solar meridian, independent of camera heading.
// Above the atmosphere the local multiple-scattering solution supplies
// ground irradiance, since the view LUT then faces away from the ground.
fn sky_fill(j: u32, n: vec3f, height: f32) -> vec3f {
  if (!has_air(j)) { return vec3f(0); }
  let h = max(0.0, height);
  if (j != u32(cam.home)) {
    let column = slant_column(j, 0.58, h);
    let fill = 1.0 - exp(-column.rayleigh - column.mie);
    var light = vec3f(0.0);
    for (var k = 0u; k < u32(system_state.star_count); k++) {
      let mu = dot(n, star_direction(j, n, h, k));
      light += irradiance(j, k) * smoothstep(-0.14, 0.22, mu);
    }
    return fill * light;
  }
  let outer = smoothstep(0.4, 11.0, max(cam.height, h));
  var local = vec3f(0.0);
  if (outer > 0.0) { local = diffuse_column(j, n, h); }
  var sky = vec3f(0.0);
  if (outer < 1.0) {
    let edge = horizon_mu(j, max(0.0, cam.height));
    let low = 0.5 + 0.5 * sqrt((0.34 - edge) / (1.0 - edge));
    let phi = atan2(-dot(cam.sun, cam.tangent), dot(cam.sun, cross(cam.tangent, cam.normal))) / TAU;
    let dome = array<vec2f, 3>(vec2f(0.5, 107.5 / 108.0), vec2f(phi, low), vec2f(phi + 0.5, low));
    for (var k = 0u; k < 3u; k++) {
      sky += textureSampleLevel(sky_lut, wrap_smp, dome[k], 0.0).rgb * select(0.26, 0.48, k == 0u);
    }
  }
  return mix(sky, local, outer);
}
fn sun_key(n: vec3f) -> vec3f {
  let j = u32(cam.home);
  return 2.6 * system_state.power * daylight(j) * beam(j, n, cam.sun, 0.0);
}
// Analytic 3D ionospheric curtain sheet intersection along strictly monotonic open
// magnetic-latitude spines (mathematically impossible to form bowties or eyeholes).
// Zero shell ribbing, zero stipple, zero atan2 seam, zero zenith hole/NaN.
fn aurora_curtains(ray: vec3f, j: u32) -> vec3f {
  let strength = worlds.aurora_strength[j];
  let altitude = max(0.0, cam.height);
  let el = dot(ray, cam.normal);
  if (strength < 0.05 || altitude >= 72.0 || el <= 0.005) {
    return vec3f(0.0);
  }
  let day = smoothstep(-0.18, 0.22, dot(cam.normal, cam.sun));
  if (day >= 0.995) { return vec3f(0.0); }
  let key = worlds.key[j];
  let spin = worlds.pole[j];
  let ref_v = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(spin.y) < 0.9);
  let t1 = normalize(cross(spin, ref_v));
  let t2 = cross(spin, t1);
  let tilt = 0.06 + 0.36 * rand_key(key, 174u);
  let tilt_az = TAU * rand_key(key, 175u);
  let pole = normalize(spin * cos(tilt) + (t1 * cos(tilt_az) + t2 * sin(tilt_az)) * sin(tilt));
  let m1 = normalize(cross(pole, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(pole.y) > 0.9)));
  let m2 = cross(pole, m1);
  let r = worlds.radius[j];
  let eye = cam.normal * (r + altitude);
  let b = dot(eye, ray);
  let r_eye2 = (r + altitude) * (r + altitude);
  let scale_h = clamp(worlds.air_scale_km[j] / 4.2, 0.78, 1.45);
  let h0 = 56.0 + 12.0 * scale_h;
  let h1 = h0 + 82.0 * scale_h;
  if (altitude >= h0) { return vec3f(0.0); }
  let r0 = r + h0; let r1 = r + h1;
  let d0 = b * b - (r_eye2 - r0 * r0);
  let d1 = b * b - (r_eye2 - r1 * r1);
  if (d0 <= 0.0 || d1 <= 0.0) { return vec3f(0.0); }
  let p0 = normalize(eye + ray * (-b + sqrt(d0)));
  let p1 = normalize(eye + ray * (-b + sqrt(d1)));
  let q0 = vec3f(dot(p0, m1), dot(p0, pole), dot(p0, m2));
  let q1 = vec3f(dot(p1, m1), dot(p1, pole), dot(p1, m2));
  let morph = u32(floor(rand_key(key, 192u) * 4.0)) & 3u;
  let speed = (0.014 + 0.022 * rand_key(key, 180u)) * select(-1.0, 1.0, rand_key(key, 179u) > 0.5);
  let drift = cam.time * speed;
  let seed_v = vec3f(rand_key(key, 181u), rand_key(key, 182u), rand_key(key, 185u));
  let pal = aurora_palette(j);
  let lower = pal[0];
  let upper = pal[1];
  let ray_f = 5.5 + 3.5 * rand_key(key, 186u);
  let off_bias = (rand_key(key, 188u) - 0.5) * 0.14;
  let ang = (rand_key(key, 176u) - 0.5) * 0.42;
  let axis = normalize(vec3f(sin(ang) * 0.34, cos(ang), -sin(ang) * 0.26));
  let tang = normalize(cross(axis, vec3f(0.0, 0.0, 1.0)));
  let lat_mid = 0.5 * (dot(q0, axis) + dot(q1, axis));
  let spacing = 0.21;
  let base_idx = floor((lat_mid - off_bias) / spacing + 0.5);
  var acc = vec3f(0.0);
  for (var k = 0; k < 3; k++) {
    let idx = base_idx + f32(k - 1);
    let off = idx * spacing + off_bias;
    let sv = seed_v + vec3f(fract(idx * 0.37), fract(idx * 0.19), fract(idx * 0.53));
    let w0 = textureSampleLevel(cells, wrap_smp, q0 * 0.95 + sv + vec3f(drift * 0.14, 0.0, -drift * 0.11), 0.0).a;
    let w1 = textureSampleLevel(cells, wrap_smp, q1 * 0.95 + sv + vec3f(drift * 0.14, 0.0, -drift * 0.11), 0.0).a;
    let s0 = dot(q0, axis) - off - (w0 - 0.5) * 0.12;
    let s1 = dot(q1, axis) - off - (w1 - 0.5) * 0.12;
    let ds = s1 - s0;
    let s_mid = 0.5 * (s0 + s1);
    // Tikhonov-regularized root: exact curtain intersection when |ds| > 0 and C-inf smooth
    // across edge-on zenith tangents (mathematically eliminates 1-pixel twist/pinch knots).
    let u_raw = 0.5 - (s_mid * ds) / (ds * ds + 0.0036);
    let u = clamp(u_raw, 0.0, 1.0);
    let d_hit = abs(mix(s0, s1, u));
    // Soft two-tier atmospheric plasma falloff (airy inner curtain + wide translucent halo).
    let w_core = 0.022 + 0.028 * exp(-abs(ds) * 10.0);
    let w_halo = w_core * 4.2;
    let end_fade = smoothstep(-0.22, 0.14, u_raw) * (1.0 - smoothstep(0.68, 1.18, u_raw));
    let plasma = (exp(-pow(d_hit / w_core, 2.0)) * 0.58 + exp(-pow(d_hit / w_halo, 2.0)) * 0.42) * end_fade;
    let q_hit = normalize(mix(q0, q1, u));
    // Crisp vertical magnetic-field ray shafts parameterized strictly along the ribbon tangent.
    let along = dot(q_hit, tang);
    let binorm = dot(q_hit, cross(axis, tang));
    let ray_coord = vec3f(along * ray_f + drift * 0.35, binorm * ray_f - drift * 0.22, fract(idx * 0.43) + seed_v.x);
    let r_a = textureSampleLevel(cells, wrap_smp, ray_coord, 0.0).a;
    let r_b = textureSampleLevel(cells, wrap_smp, ray_coord * 2.35 + vec3f(0.31, -0.47, 0.19), 0.0).a;
    let rays = 0.18 + 1.45 * pow(smoothstep(0.24, 0.80, 0.58 * r_a + 0.42 * r_b), 1.6);
    let along_mask = smoothstep(0.22, 0.74, textureSampleLevel(cells, wrap_smp, q_hit.yzx * 1.15 - sv, 0.0).a);
    // Bright luminous lower edge (~95 km) streaming smoothly upward into airy translucent rays.
    let border = 0.82 * exp(-pow((u - 0.07) / 0.075, 2.0));
    let column = smoothstep(0.0, 0.10, u) * exp(-u * 2.7) * (1.0 - smoothstep(0.64, 1.0, u));
    let col = mix(lower, upper, smoothstep(0.10, 0.68, u));
    let row_w = 0.55 + 0.45 * sin(idx * 2.31 + seed_v.y * TAU);
    acc += col * plasma * along_mask * rays * (column + border) * row_w;
  }
  let gain = 0.52 + 0.82 * strength;
  let vis = (1.0 - smoothstep(24.0, 64.0, altitude)) * smoothstep(0.005, 0.16, el);
  return acc * gain * strength * vis * (1.0 - 0.97 * day);
}
fn sky_dome(ray: vec3f, path: vec4f) -> vec3f {
  let j = u32(cam.home);
  let glare = saturate(dot(path.rgb, vec3f(2.5, 5.0, 1.1)));
  var background = vec3f(0.0);
  let warp_dim = 1.0 - 0.95 * smoothstep(0.55, 0.96, cam.warp);
  let aur_dim = select(1.0, 1.0 - 0.72 * worlds.aurora_strength[j] * (1.0 - smoothstep(24.0, 70.0, max(0.0, cam.height))), j < 24u);
  let air = has_air(j) && cam.height > 0.0;
  // Daytime atmosphere completely masks faint interstellar dust below the stratosphere
  // (fixes brown nebula bleeding into daytime blue skies and skips 3D ISM reads).
  let day_mask = select(0.0, smoothstep(-0.14, 0.12, dot(cam.normal, cam.sun))
    * (1.0 - smoothstep(14.0, 44.0, max(0.0, cam.height)))
    * smoothstep(0.02, 0.22, worlds.pressure_bar[j]), has_air(j));
  let gal_vis = (1.0 - smoothstep(0.18, 0.55, glare)) * (1.0 - 0.99 * day_mask) * warp_dim * aur_dim;
  if (gal_vis > 0.004 && path.a > 0.10) { background = galactic_dust(ray) * gal_vis; }
  if (j < 24u) { background += aurora_curtains(ray, j); }
  let angle = dot(ray, cam.normal) - horizon_mu(j, max(0.0, cam.height));
  let air_soft = mix(worlds.air[j], vec3f(dot(worlds.air[j], vec3f(0.28, 0.58, 0.14))), 0.42);
  let veil = select(0.0, 0.28 * exp(-abs(angle) * 4.7) * smoothstep(6.0, 22.0, cam.height)
    * (1.0 - smoothstep(22.0, select(58.0, 96.0, worlds.climate[j] == 7u), cam.height)) * smoothstep(-0.16, 0.25, dot(cam.normal, cam.sun)), air);
  return path.rgb + path.a * (background * (1.0 - veil) + air_soft * veil);
}
@fragment
fn fs_sky(in: Screen) -> @location(0) vec4f {
  if (map_state.open == 1) { return map_sky_backdrop(in.q); }
  let ray = sight(in.q);
  if (cam.submerged >= 1.0) { return vec4f(underwater_bg(ray), 1.0); }
  var c = sky_dome(ray, sky_path(ray));
  if (cam.submerged > 0.0) { c = mix(c, underwater_bg(ray), immersion(ray)); }
  return vec4f(c, 1.0);
}
// Near connected segment of a spherical atmosphere. Intersect the outer
// sphere, remove the inner sphere and stop at the opaque planetary horizon.
fn body_cloud_layer(r: f32, giant: bool) -> vec2f {
  if (giant) { return vec2f(-12.0, 27.0); }
  let base = cloud_base_km();
  let top = min(11.5, max(base + 1.8, 0.065 * r));
  return vec2f(base, top);
}
fn cloud_layer(giant: bool) -> vec2f {
  return body_cloud_layer(worlds.radius[cam.home], giant);
}
// Visible path through an annulus. Grazing rays can enter it twice
// without striking the solid surface in between. Sample both segments
// in one march, skipping the empty chord under the base of the clouds.
struct CloudArc {
  start: f32,
  path: f32,
  first: f32,
  gap: f32,
}
fn cloud_interval(ray: vec3f, r: f32, layer: vec2f) -> CloudArc {
  let b = (r + cam.height) * dot(cam.normal, ray);
  let delta = (layer - cam.height) * (2.0 * r + layer + cam.height);
  let d = b * b + delta;
  if (d.y <= 0.0) { return CloudArc(); }
  let s = sqrt(max(d, vec2f(0.0)));
  let entry = max(0.0, -b - s.y);
  let exit = -b + s.y;
  if (exit <= entry) { return CloudArc(); }
  let blocked = b < 0.0 && (layer.x < 0.0 || b * b >= cam.height * (2.0 * r + cam.height));
  if (cam.height <= layer.x) {
    if (blocked) { return CloudArc(); }
    let start = max(0.0, -b + s.x);
    return CloudArc(start, exit - start, exit - start, 0.0);
  }
  if (d.x > 0.0 && b < 0.0) {
    let first = max(0.0, -b - s.x - entry);
    if (blocked) { return CloudArc(entry, first, first, 0.0); }
    return CloudArc(entry, first + exit + b - s.x, first, 2.0 * s.x);
  }
  return CloudArc(entry, exit - entry, exit - entry, 0.0);
}
// Local passes specialise their inner loops at pipeline creation. All
// other views (including remote planets) read the actual weather kind.
override cloud_mode: u32 = 0u;
const GIANT_DECK = 1u;
const DRY_SKY = 2u;
const RAIN_SKY = 3u;
fn cloud_weather(j: u32) -> u32 {
  return select(worlds.weather_kind[j], 0u, cloud_mode == DRY_SKY || cloud_mode == GIANT_DECK);
}
fn raining(kind: u32) -> bool {
  return cloud_mode == RAIN_SKY || kind == 1u || kind == 6u;
}
// All views sample the same planet-local field. The key carries the
// decoded climate as well as the seed. Neither camera nor frame history
// participates in this function, including on distant, unvisited bodies.
struct CloudKey {
  shift: vec3f,
  radius: f32,
  pole: vec3f,
  cover: f32,
  intensity: f32,
  weather_kind: u32,
  giant: bool,
  front: f32,
  deck: vec4f,
}
// Curtains, drops, parent clouds and ripples follow the same column.
fn wet_cell(j: u32, normal: vec3f) -> f32 {
  let p = normal * worlds.radius[j];
  let pressure = storm_cell(worlds.key[j], p.x, p.y, p.z, cam.time);
  return moist_front(pressure, worlds.cloud_cover[j], dot(normal, worlds.pole[j]));
}
// Sample the pressure once per cloud column for extinction, light and lightning.
fn cloud_key(j: u32, normal: vec3f) -> CloudKey {
  let key = worlds.key[j];
  let r = worlds.radius[j];
  let wx = cloud_weather(j);
  let intensity = worlds.weather_intensity[j];
  let giant = worlds.climate[j] == 7u;
  var front = 0.0;
  if (raining(wx)) {
    front = wet_cell(j, normal);
  } else if (wx == 4u) {
    let ground = normal * r;
    front = storm_cell(key, ground.x, ground.y, ground.z, cam.time);
  }
  let shift = vec3f(rand_key(key, 86u), rand_key(key, 87u), rand_key(key, 88u));
  return CloudKey(shift, r, worlds.pole[j], worlds.cloud_cover[j], intensity, wx, giant, front, vec4f(1.0));
}
struct CloudSample {
  rho: f32,
  curl: f32,
  front: f32,
  uv: vec3f,
  large: f32,
  humidity: f32,
  empty: bool,
}
fn cloud_density(n: vec3f, h: f32, planet: CloudKey, time: f32) -> CloudSample {
  return cloud_parcel(n, h, planet, time, 0.0);
}
fn cloud_parcel(unit_planet_dir: vec3f, alt_km: f32, planet_key: CloudKey, time: f32, lod: f32) -> CloudSample {
  let giant = planet_key.giant;
  let layer = body_cloud_layer(planet_key.radius, giant);
  let h = (alt_km - layer.x) / (layer.y - layer.x);
  if (h <= 0.0 || h >= 1.0 || planet_key.cover <= 0.02) { return CloudSample(); }
  let shift = planet_key.shift;
  let ground = unit_planet_dir * planet_key.radius;
  let wind = vec3f(-0.037, 0.011, 0.018) * select(1.0, 4.75, giant);
  let size = select(1.0, 1.38, giant);
  var parcel = ground + unit_planet_dir * alt_km;
  if (!giant) {
    let lat = dot(unit_planet_dir, planet_key.pole);
    let east = cross(planet_key.pole, unit_planet_dir);
    let jet = sin(16.0 * lat + shift.y * TAU);
    let centre = normalize(shift - 0.5);
    let alignment = dot(centre, unit_planet_dir);
    // Taper Gaussian spiral tail before skipping rotation.
    if (abs(alignment) > 0.75) {
      let arm = unit_planet_dir - centre * sign(alignment);
      let twist = 5.2 * exp(-36.0 * (1.0 - abs(alignment))) * sign(alignment)
        * smoothstep(0.75, 0.82, abs(alignment));
      parcel += planet_key.radius * ((cos(twist) - 1.0) * arm + sin(twist) * cross(centre, arm));
    }
    let jet_scale = min(1.0, planet_key.radius / 180.0);
    parcel += east * (jet * 18.0 + 4.2 * h) * jet_scale;
  }
  let q = (parcel + wind * time) * (0.0186 / size) + shift;
  // Volumetric shear and curl (no UV seam or distance LOD discontinuity).
  let broad = textureSampleLevel(cells, wrap_smp, vec3f(q.y, -q.z, q.x) * 0.287, lod);
  let warp = (broad.arg - vec3f(0.5, 0.48, 0.32)) * vec3f(0.18, 0.043, 0.028);
  let uv = q + warp + vec3f(0.022, -0.116, 0.16) * (broad.a - 0.5);
  let base = textureSampleLevel(cells, wrap_smp, uv, lod);
  let wx = planet_key.weather_kind;
  let rain = raining(wx);
  var front = planet_key.intensity * planet_key.front;
  if (giant) {
    // Broad convective cells supply pressure fronts on gas giants.
    front = planet_key.intensity * smoothstep(0.26, 0.73, 0.46 * broad.a + 0.19 * broad.r + 0.35 * planet_key.deck.a);
  }
  var humidity = (planet_key.cover - 0.5) * 0.54 + (broad.a - 0.5) * 0.22
    + 0.14 * front - select(0.0, 0.19, wx == 5u);
  if (giant) { humidity = 0.17 + 0.22 * (planet_key.cover - 0.8) + 0.16 * (planet_key.deck.a - 0.5); }
  let storm_lift = select(0.0, smoothstep(0.18, 0.82, planet_key.front), rain && !giant);
  let rain_core = select(0.0, smoothstep(0.46, 0.76, planet_key.front), rain && !giant);
  if (!giant) {
    let abs_lat = abs(dot(unit_planet_dir, planet_key.pole));
    let convergence = 1.0 - smoothstep(0.04, 0.22, abs_lat);
    let subsidence = smoothstep(0.26, 0.38, abs_lat) * (1.0 - smoothstep(0.57, 0.68, abs_lat));
    humidity += 0.07 + 0.07 * convergence - 0.12 * subsidence + 0.22 * storm_lift * (0.35 + 0.65 * broad.a);
    let column = (broad.a - 0.5) * 0.85 + (base.a - 0.5) * 0.92 + (base.r - 0.5) * 0.19 + humidity;
    if (column < -0.19 && rain_core <= 0.0) {
      var air: CloudSample;
      air.empty = true;
      return air;
    }
  }
  let puff = vec3f(-q.z, q.x, -q.y) * 2.25 + (base.aar - 0.5) * 0.22;
  var curl = 0.0;
  if (lod < 1.0) {
    let edge = textureSampleLevel(cells, wrap_smp, puff, 1.75 + lod);
    curl = 0.34 * (edge.a - 0.5) + 0.08 * (edge.r - 0.48);
  }
  let erosion = curl * (1.0 - 0.20 * front);
  let cirrus = smoothstep(0.68, 0.84, h) * (1.0 - smoothstep(0.84, 0.98, h)) * smoothstep(0.52, 0.82, 0.65 * broad.a + 0.35 * base.a);
  let base_rho = cloud_profile(base, broad.a, humidity, h, erosion, giant);
  let core_floor = 0.08 + 0.22 * smoothstep(0.68, 0.76, planet_key.front);
  let feather = rain_core * rain_core;
  let core_veil = feather * smoothstep(0.0, 0.34, h) * (1.0 - smoothstep(0.38, 0.92, h))
    * clamp(0.14 + 0.64 * base.a + 0.36 * broad.a + 0.44 * erosion, core_floor, 0.92);
  let rho = max(base_rho, core_veil) + select(0.045 * cirrus, 0.0, giant);
  return CloudSample(rho, curl, front, uv, broad.a, humidity, false);
}
struct CloudLight {
  sun: vec3f,
  direct: vec3f,
  ambient: vec3f,
  phase: f32,
}
fn cloud_light(j: u32, up: vec3f, ray: vec3f, planet: CloudKey) -> CloudLight {
  let sun = select(normalize(-worlds.pos[j] - up * planet.radius), cam.sun, j == u32(cam.home));
  let theta = dot(ray, sun);
  let phase = phase_hg(theta, 0.70) * 0.72 * select(1.0, cam.sun_visible, j == u32(cam.home)) + phase_hg(theta, -0.29) * 0.28;
  let h = select(7.1, 12.0, planet.giant);
  var direct = vec3f(0.0);
  for (var i = 0u; i < u32(system_state.star_count); i++) {
    let l = star_direction(j, up, h, i);
    let term = smoothstep(-0.21, -0.02, dot(up, l));
    direct += irradiance(j, i) * beam(j, up, l, h) * solar(j, up, l) * term;
  }
  // Local diffuse column avoids dome illumination rotation during ascent.
  var fill = vec3f(0.0);
  if (j == u32(cam.home) && !planet.giant) {
    fill = diffuse_column(j, up, h * 0.35);
  } else {
    fill = sky_fill(j, up, h * 0.35);
  }
  let ambient = 0.74 * fill + 0.002;
  return CloudLight(sun, direct, ambient, phase);
}
fn cloud_extinction(giant: bool) -> f32 {
  return select(0.69, 0.39 / 1.38, giant);
}
// Shared illuminated parcel model across both integrations.
fn droplet(s: CloudSample, planet: CloudKey, light: CloudLight, up: vec3f, h: f32) -> vec3f {
  let giant = planet.giant;
  let layer = body_cloud_layer(planet.radius, giant);
  let sun = light.sun;
  var optical = 0.63 * s.rho;
  let sun_probe = smoothstep(-0.22, -0.02, dot(up, sun));
  if (sun_probe > 0.0) {
    // Filtered probe at the optical centroid of the sunward column.
    let depth = 2.465;
    let density = textureSampleLevel(cells, wrap_smp, s.uv + sun * (depth * 0.0186), 1.36);
    let dh = select(1.0, 1.38, giant) * dot(sun, up) / (layer.y - layer.x);
    optical += 4.53 * sun_probe * cloud_profile(density, s.large, s.humidity, h + dh * depth, 0.0, giant);
  }
  let beer = exp(-optical);
  let powder = 1.0 - exp(-2.2 * s.rho);
  let bounce = 0.34 * exp(-0.42 * optical) + 0.095 * exp(-0.13 * optical);
  let silver = min(5.7, light.phase) * beer * (0.066 + 0.19 * (1.0 - s.rho));
  let scatter_light = beer * (0.37 + 0.57 * powder) + bounce * (0.29 + 0.57 * powder) + silver;
  if (giant) {
    let peak = smoothstep(0.16, 0.76, h + 0.21 * s.curl);
    let tint = mix(planet.deck.rgb * planet.deck.rgb, planet.deck.rgb, peak);
    let key = (0.31 + 2.9 * peak) * (beer + 0.42 * bounce + silver) * max(0.2, 1.0 + 3.8 * s.curl);
    return tint * (light.ambient * (0.08 + 0.38 * peak) + light.direct * key);
  }
  let relief = s.curl * (1.85 + 1.1 * s.front);
  let lit = (0.28 + 1.32 * h) * (scatter_light + 0.065 * (1.0 - 0.35 * s.front)) * max(0.28, 1.0 + relief);
  let underside = 0.22 * (1.0 - smoothstep(0.0, 0.45, h));
  let ambient = light.ambient * (0.54 + 0.84 * h + underside) * (1.0 - 0.26 * s.front);
  return planet.deck.rgb * (ambient + light.direct * ((1.0 - 0.52 * s.front) * lit));
}
struct CloudColumn {
  light: vec4f,
  altitude: f32,
}
// Integrate along the actual line of sight in either direction: down
// from orbit or up from a wave, with the same density and light model.
fn short_column(j: u32, n: vec3f, ray: vec3f, height: f32, weight: f32, upward: bool, deck: vec4f) -> CloudColumn {
  if (weight <= 0.0 || worlds.cloud_cover[j] <= 0.02) { return CloudColumn(); }
  let r = worlds.radius[j];
  let p = n * (r + height);
  let arc = select(-ray, ray, upward);
  let b = dot(p, arc);
  let layer = body_cloud_layer(r, worlds.climate[j] == 7u);
  let lo = max(vec2f(height), layer);
  let ends = max(vec2f(0.0), sqrt(max(vec2f(0.0), b * b + (lo - height) * (2.0 * r + lo + height))) - b);
  let start = select(-ends.y, ends.x, upward);
  let span = ends.y - ends.x;
  return orbital_cloud(j, p, ray, CloudArc(start, span, span, 0.0), weight, deck);
}
// Integrate both legs of a grazing ray. The gap between banks is clear
// air. A wave and a distant body use just the connected near segment.
fn orbital_cloud(j: u32, p: vec3f, ray: vec3f, arc: CloudArc, weight: f32, deck: vec4f) -> CloudColumn {
  let r = worlds.radius[j];
  let layer = body_cloud_layer(r, worlds.climate[j] == 7u);
  let mid = normalize(p + ray * (arc.start + 0.5 * arc.first));
  var planet = cloud_key(j, mid);
  planet.deck = deck;
  let light = cloud_light(j, mid, ray, planet);
  let extinction = cloud_extinction(planet.giant) * weight;
  var c = vec4f(0.0);
  var altitude = 0.0;
  let steps = 5.0 + clamp((arc.path - (layer.y - layer.x) * 1.5) * 0.08, 0.0, 5.0);
  let stride = arc.path / steps;
  let foot_km = 2.0 * max(0.0, arc.start + 0.5 * arc.first) / (cam.focal * cam.view_h);
  let lod = select(0.0, max(0.0, log2(max(0.001, foot_km) * (0.0186 / select(1.0, 1.38, planet.giant)) * f32(textureDimensions(cells).x))), arc.start > 0.0);
  for (var k = 0.0; k < steps; k += 1.0) {
    let step = stride * min(1.0, steps - k);
    let d = k * stride + 0.5 * step;
    let at = p + ray * (arc.start + d + select(0.0, arc.gap, d > arc.first));
    let radius = length(at);
    let up = at / radius;
    let sample = cloud_parcel(up, radius - r, planet, cam.time, lod);
    if (sample.rho <= 0.0) { continue; }
    let h = (radius - r - layer.x) / (layer.y - layer.x);
    let absorb = 1.0 - exp(-extinction * step * sample.rho);
    let color = droplet(sample, planet, light, up, h);
    let contribution = (1.0 - c.a) * absorb;
    altitude += (radius - r) * contribution;
    c += vec4f(color, 1.0) * contribution;
  }
  return CloudColumn(c, altitude / max(c.a, 1e-6));
}
fn cloud_twilight(c: vec3f, up: vec3f) -> vec3f {
  let day = smoothstep(-0.20, 0.08, dot(up, cam.sun));
  let night = 0.035 + 0.965 * smoothstep(-0.34, -0.06, dot(up, cam.sun));
  let tint = dot(c, vec3f(0.21, 0.72, 0.07)) * vec3f(0.46, 0.62, 0.88);
  return mix(tint * night, c, day);
}
fn shell_bounds(r: f32, giant: bool) -> vec2f {
  if (giant) { return vec2f(156.0, 210.0); }
  return vec2f(min(100.0, 1.8 * r), min(145.0, 2.5 * r));
}
fn shell_blend(r: f32, giant: bool) -> f32 {
  let b = shell_bounds(r, giant);
  return smoothstep(b.x, b.y, cam.height);
}
fn shell_light(j: u32, ray: vec3f, arc: CloudArc) -> vec4f {
  let giant = worlds.climate[j] == 7u;
  let r = worlds.radius[j];
  let blend = shell_blend(r, giant);
  if (blend <= 0.0) { return vec4f(0.0); }
  let eye = (cam.normal + cam.remainder) * (r + cam.height);
  let distance = arc.start + 0.45 * min(arc.first, 39.0);
  var weight = blend;
  let up = normalize(eye + ray * distance);
  var towers = 1.0;
  var deck = vec4f(1.0);
  if (giant) {
    let foot = 2.0 * distance / (r * cam.focal * cam.view_h);
    deck = deck_tint(giant_field(j, up, foot));
    weight = blend * (1.0 - smoothstep(0.004, 0.019, foot));
    towers = 0.19 + 0.32 * worlds.eddy[j];
  }
  // Fade the cloud shell softly at the exact solid-planet horizon so
  // clouds never protrude past a planet or small moon limb as a floating halo.
  let layer = body_cloud_layer(r, giant);
  let r_top = r + layer.y;
  let limb_edge = select(sqrt(max(0.0, 1.0 - (r * r) / (r_top * r_top))), 0.22, giant);
  let limb = smoothstep(limb_edge * 0.96, limb_edge + select(0.18, 0.26, giant), abs(dot(normalize(eye + ray * arc.start), ray)));
  let shell = orbital_cloud(j, eye, ray, arc, weight, deck).light * towers * limb;
  let path = aerial_path(ray, distance);
  return vec4f(cloud_twilight(shell.rgb, up) * path.a + shell.a * path.rgb, shell.a);
}
@fragment
fn fs_cloud_shell(in: Screen) -> CloudPixel {
  let j = u32(cam.home);
  let ray = sight(in.q);
  let arc = cloud_interval(ray, worlds.radius[j], body_cloud_layer(worlds.radius[j], worlds.climate[j] == 7u));
  if (arc.path <= 0.0) { return CloudPixel(); }
  return CloudPixel(shell_light(j, ray, arc), NEAR / max(NEAR, arc.start * dot(ray, cam.forward)));
}
fn cloud_profile(base: vec4f, large: f32, humidity: f32, h: f32, erosion: f32, giant: bool) -> f32 {
  let column = (large - 0.5) * 0.85 + (base.a - 0.5) * 0.92 + (base.r - 0.5) * 0.19 + humidity;
  if (giant) {
    // The continuous deck ends below -4 km. Only broken updrafts reach the flight corridor.
    let level = clamp(0.125 + 0.14 * (column - humidity), 0.08, 0.16);
    let deck = 1.0 - smoothstep(level - 0.04, level + 0.04, h);
    let top = 0.44 + 0.55 * smoothstep(0.16, 0.56, column);
    let tower = smoothstep(0.31, 0.55, column + 1.6 * erosion) * (1.0 - smoothstep(0.58 * top, top, h));
    return max(deck, tower);
  }
  let cap = 0.36 + smoothstep(-0.14, 0.31, column) * 0.50;
  let flank = smoothstep(0.0, 0.28, h) * (1.0 - smoothstep(cap * 0.38, cap, h));
  let body = column - 0.13 - 0.19 * (1.0 - flank);
  let core = smoothstep(-0.14, 0.06, body);
  return smoothstep(-0.088, 0.162, body + erosion * core) * flank;
}
// Average optical depth across the two dominant cloud levels. Mip
// filtering widens the penumbra at grazing incidence. Both probes use
// the actual advected, curl-warped field and its precipitation front.
fn cloud_shadow(p: vec3f, j: u32) -> f32 {
  if (worlds.cloud_cover[j] <= 0.02) { return 1.0; }
  let r = worlds.radius[j];
  let h = length(p) - r;
  let b = dot(p, cam.sun);
  if (b < -0.16 * r || h > 10.0) { return 1.0; }
  let height = 5.8;
  let travel = max(0.0, sqrt(max(0.0, b * b + (height - h) * (2.0 * r + height + h))) - b);
  let up = normalize(p + cam.sun * travel);
  let planet = cloud_key(j, up);
  let lod = 1.55 + 0.63 * smoothstep(6.0, 32.0, travel);
  let shade = cloud_parcel(up, max(h, height), planet, cam.time, lod).rho;
  return exp(-3.84 * shade * (1.0 - smoothstep(6.0, 10.0, h)));
}
// Sample a finite volume between the eye and the projected terrain.
// Stretched cells give falling rain a slant. Dust rolls in a ground-hugging
// front and spores settle through a much shallower illuminated layer.
const WEATHER_REACH = 11.0;
// Wind is the y component of curl(0, 0, A(y,t) sin(kx + phase(y,t)) / k).
// The periodic volume supplies both the amplitude and phase of the shear.
fn airflow(mid: vec3f, key: u32) -> f32 {
  let uv = (mid.xz + mid.y * vec2f(0.462, -0.283)) / 976.0;
  let p = vec3f(uv.y, rand_key(key, 86u), rand_key(key, 87u) + cam.time * 0.0031);
  let field = textureSampleLevel(cells, wrap_smp, p, 1.0);
  return -0.33 * field.a * cos(3.0 * TAU * uv.x + TAU * field.r);
}
fn weather_column(j: u32, eye: vec3f, ray: vec3f, reach: f32, pixel: vec2u) -> vec4f {
  let kind = cloud_weather(j);
  if (kind == 0u || worlds.weather_intensity[j] <= 0.01 || cam.height >= 14.0 || cam.submerged >= 1.0) { return vec4f(0.0); }
  let rain = raining(kind);
  let dust = !rain && kind == 3u;
  let spore = !rain && kind == 5u;
  let key = select(worlds.key[j], worlds.bio_seed[j], spore);
  // Integrate a 30 m smooth extinction ramp at the supporting surface.
  let soft = 0.03;
  let clipped = max(0.0, reach - 0.5 * min(reach, soft));
  let span = min(clipped, select(WEATHER_REACH, 5.4, dust));
  let mid = eye + ray * select(span, WEATHER_REACH, rain) * 0.39;
  var air = worlds.weather_intensity[j] * (1.0 - smoothstep(8.0, 14.0, cam.height));
  if (!rain) {
    let front = storm_cell(key, mid.x, mid.y, mid.z, cam.time);
    air *= 0.068 + 0.932 * front;
  }
  let height = select(0.52, 0.18, rain || kind == 4u);
  let drift = select(0.016, 0.047, dust) * cam.time;
  let rate = select(0.197, 0.086, rain);
  // The wind frame varies slowly. Keep it fixed across ridge silhouettes.
  let axis = vec3f(0.33, 1.0, 0.48);
  let up = normalize(mid);
  let gust = cross(axis, up) * (1.0 + 0.1 * airflow(mid, key));
  let fall = select(vec3f(0.0), up - 0.44 * gust - 0.54 * cross(up, gust), rain);
  let start = (eye - drift * gust) * rate + rand_key(key, 41u);
  let count = select(select(3u, 5u, dust), 8u, rain);
  let step = 1.0 / f32(count);
  let ign = fract(52.9829189 * fract(dot(vec2f(pixel), vec2f(0.06711056, 0.00583715))));
  var density = 0.0;
  var sand = 0.0;
  for (var i = 0u; i < count; i++) {
    let sample = (f32(i) + 0.47) * step;
    var t = select(sample, sample * sample, dust) * span;
    var width = span * step;
    if (rain) {
      // Quadratic spacing resolves the near field. Terrain clips only
      // the final interval, leaving every other sample in place.
      let u = f32(i) * step;
      let lo = WEATHER_REACH * u * u;
      if (lo >= span) { break; }
      width = min(span, WEATHER_REACH * (u + step) * (u + step)) - lo;
      let jitter = fract(ign + f32(i) * 0.618034) - 0.5;
      t = lo + width * (0.5 + jitter * mix(0.012, 0.14, smoothstep(0.7, 3.0, lo)));
    }
    let p = eye + ray * t;
    let radius = length(p);
    let h = max(0.0, radius - worlds.radius[j]);
    if (rain) {
      if (h >= cloud_base_km() || h <= 0.0) { continue; }
      let front = wet_cell(j, p / radius);
      width *= rain_front(front) * rain_ceiling(h) * smoothstep(0.06, 0.36, t)
        * exp(-0.24 * t) * (1.0 - smoothstep(0.55 * WEATHER_REACH, WEATHER_REACH, t));
      if (width <= 0.0) { continue; }
    }
    let q = start + (ray * t - fall * h) * rate;
    // Resolve the broad sheets, filtering fine cells at the length
    // of each stratum so depth jitter cannot alias them into a grid.
    let lod = select(0.9, 1.4 + 0.85 * t / (1.0 + 0.45 * t), rain);
    let eddy = textureSampleLevel(cells, wrap_smp, q, lod);
    let sheet = smoothstep(0.294, 0.7, eddy.a + 0.37 * (eddy.r - 0.5));
    let top = select(1.0, 1.0 - smoothstep(0.44, 2.2, h - sheet), dust || spore);
    if (dust) {
      // Saltating grains skim the ground in sheets. Stretch the
      // turbulence with the wind, let each height travel at its own
      // speed and integrate shorter spans between the lens and front.
      let flow = p - gust * cam.time * (0.037 + 0.044 * h);
      let stream = vec3f(dot(flow, axis) * 1.32, 4.6 * h + 0.57 * eddy.a, dot(flow, AX) * 0.47);
      let roll = textureSampleLevel(cells, wrap_smp, stream * 0.38 + 0.14 * eddy.agr, 0.64);
      let filament = textureSampleLevel(cells, wrap_smp, stream + 0.19 * roll.raa, 0.36);
      let line = smoothstep(0.49, 0.73, 0.54 * roll.a + 0.46 * filament.r);
      let band = exp(-h * 2.62) * line * (1.0 - smoothstep(0.26, 2.2, t));
      sand += band;
      density += width * (top * exp(-h * height) * (0.11 + 0.24 * sheet) * (2.0 * sample) + 0.41 * band);
    } else if (rain) {
      // Far threads merge into a sheet. Use the mean of the fine
      // octave once one stratum covers several precipitation cells.
      var line = 0.5;
      let threads = 1.0 - smoothstep(1.7, 6.3, t);
      if (threads > 0.0) {
        let stripe = textureSampleLevel(cells, wrap_smp, q * 3.28 + eddy.aar * 0.18, lod + 0.45);
        line = mix(line, smoothstep(0.25, 0.74, 0.57 * stripe.a + 0.43 * stripe.r), 0.53 * threads);
      }
      density += width * exp(-h * height) * (0.14 + 3.45 * sheet * (0.12 + 1.84 * line));
    } else {
      density += width * top * exp(-h * height) * (0.24 + 1.43 * sheet);
    }
  }
  let rock_dust = mix(worlds.rock_hi[j], worlds.accent[j], 0.45);
  let air_tint = mix(worlds.haze[j], worlds.air[j], 0.35);
  let colors = array<vec3f, 8>(
    vec3f(0.0),
    mix(vec3f(0.11, 0.13, 0.15), air_tint * 0.26, 0.55),
    mix(vec3f(0.46, 0.52, 0.58), worlds.air[j] * 0.52 + vec3f(0.24), 0.5),
    rock_dust * 0.92,
    mix(worlds.rock_lo[j] * 1.4, vec3f(0.56, 0.15, 0.035), 0.48),
    mix(worlds.flora_tint[j], worlds.biolum[j], 0.55) * 0.58,
    mix(worlds.water_shallow[j], worlds.haze[j], 0.42) * 0.78,
    mix(worlds.haze[j], worlds.accent[j], 0.48) * 0.56,
  );
  let beta = array<f32, 8>(0.0, 0.34, 0.106, 0.21, 0.056, 0.143, 0.195, 0.44);
  let phase = 0.79 + 0.26 * cam.sun_visible * pow(saturate(dot(ray, cam.sun)), 4.0);
  let day = smoothstep(-0.16, 0.26, dot(cam.normal, cam.sun));
  let lit = phase * (0.033 + day * system_state.power) + select(0.0, 0.13, spore || kind == 7u);
  let alpha = 1.0 - exp(-density * air * beta[kind] * smoothstep(0.0, soft, reach));
  let grains = rock_dust * (0.42 * sand);
  let suspended = select(0.0, 0.24 * air * day * smoothstep(0.08, 2.4, reach), dust);
  let cover = alpha + (1.0 - alpha) * suspended;
  return vec4f((colors[kind] + grains) * lit * cover, cover);
}
// Select the jet on the upper pressure deck before testing opaque
// geometry. A foreground ring must never drag a storm toward the eye.
fn column_deck(ray: vec3f, arc: CloudArc) -> vec4f {
  if (cloud_mode != GIANT_DECK || arc.path <= 0.0) { return vec4f(1.0); }
  let j = u32(cam.home);
  let eye = (cam.normal + cam.remainder) * (worlds.radius[j] + cam.height);
  let d = arc.start + 0.45 * min(arc.first, 39.0);
  return deck_tint(giant_field(j, normalize(eye + ray * d), 2.0 * d / (worlds.radius[j] * cam.focal * cam.view_h)));
}
fn march_column(ray: vec3f, reach_to_ground: f32, pixel: vec2u, arc: CloudArc, deck: vec4f) -> Volume {
  let j = u32(cam.home);
  let r = worlds.radius[j];
  let eye = (cam.normal + cam.remainder) * (r + cam.height);
  let weather = weather_column(j, eye, ray, reach_to_ground, pixel);
  let air = Volume(weather, vec2f(column_stop(reach_to_ground, arc), min(3.0, reach_to_ground)));
  if (worlds.cloud_cover[j] <= 0.02) { return air; }
  let giant = cloud_mode == GIANT_DECK;
  let volume_share = 1.0 - shell_blend(r, giant);
  if (volume_share <= 0.0) { return air; }
  let layer = cloud_layer(giant);
  let hit = reach_to_ground - arc.start;
  if (arc.path <= 0.0 || hit <= 0.0) { return air; }
  let segment = min(arc.path, min(hit, arc.first) + max(0.0, hit - arc.first - arc.gap));
  let inv_span = 1.0 / (layer.y - layer.x);
  let size = select(1.0, 1.38, giant);
  let near_deck = 1.0 - smoothstep(layer.y, layer.y + 18.0, cam.height);
  let inside = near_deck * smoothstep(layer.x - 2.0, layer.x + 2.0, cam.height);
  let limit = size * 67.0;
  let wx = cloud_weather(j);
  let rain = raining(wx);
  let shoulder = 0.26 * limit;
  let blend = max(0.0, shoulder - abs(segment - limit));
  let capped = min(segment, limit) - 0.25 * blend * blend / shoulder;
  let reach = mix(segment, capped, inside);
  let spacing = select(0.78, 0.46, giant) / (1.0 + 0.013 * arc.start);
  let strata = mix(4.0, 7.0, smoothstep(0.0, layer.y - layer.x, reach));
  // Move continuously to orbital spacing without integrating a second shell.
  let sb = shell_bounds(r, giant);
  let orbit = select(smoothstep(min(48.0, 0.85 * r), sb.x, cam.height), smoothstep(23.0, 156.0, cam.height), giant);
  let close_steps = select(strata, 10.0 + 5.0 * inside, giant) + min(50.0, reach / size * spacing);
  let count = mix(close_steps, 5.0 + clamp((reach - 1.5 / inv_span) * 0.08, 0.0, 5.0), orbit);
  let concentrate = (0.26 * near_deck + 0.37 * inside) * smoothstep(0.0, 14.0, reach);
  let jitter = fract(52.9829189 * fract(dot(vec2f(pixel), vec2f(0.06711056, 0.00583715))));
  let mid = eye + ray * (arc.start + reach * 0.45);
  let up = normalize(mid);
  var planet = cloud_key(j, up);
  planet.giant = giant;
  planet.deck = deck;
  let light = cloud_light(j, up, ray, planet);
  let theta = dot(ray, light.sun);
  let storm_on = (rain || wx == 4u || giant) && reach > 2.0;
  let lightning_key = worlds.key[j];
  let lightning_reach = smoothstep(2.0, 11.0, reach);
  let sunlit = light.direct * (1.0 - 0.63 * planet.intensity * planet.front);
  let extinction = cloud_extinction(giant) * volume_share;
  var distance_sum = 0.0;
  var transmittance = 1.0;
  var radiance = vec3f(0.0);
  var aerosol = 0.0;
  let inv_count = 1.0 / count;
  var i = 0.0;
  var skipped = false;
  var refine_until = 0.0;
  while (i < count) {
    let start = i * inv_count;
    let travel = reach * mix(start, start * start, concentrate);
    let u = min(1.0, (i + 1.0) * inv_count);
    let stop = reach * mix(u, u * u, concentrate);
    let width = stop - travel;
    let phase_offset = jitter - 0.5;
    let jitter_width = select(0.48, 0.56, giant) * (1.0 - 0.85 * orbit);
    let pos = mix(travel, stop, 0.5 + phase_offset * jitter_width);
    let t = arc.start + pos + select(0.0, arc.gap, pos > arc.first);
    let p = eye + ray * t;
    let radius = length(p);
    let h = (radius - r - layer.x) * inv_span;
    let intersection = smoothstep(0.0, 0.03, reach_to_ground - t);
    if (giant) {
      // Thin the haze above the convective deck. Constant density up
      // to the outer sphere draws its tangent across the clear sky.
      let path = width * (1.0 - smoothstep(0.58, 1.0, h));
      aerosol += path * intersection;
    }
    let sample = cloud_density(p / radius, radius - r, planet, cam.time);
    if (skipped && !sample.empty) {
      refine_until = i;
      i -= 1.0;
      skipped = false;
      continue;
    }
    skipped = sample.empty && orbit < 0.25 && count >= 24.0 && i >= refine_until && i + 2.0 < count
      && (arc.gap == 0.0 || travel >= arc.first);
    i += select(1.0, 2.0, skipped);
    let tail = 1.0 - inside * smoothstep(0.56 * limit, limit, pos);
    let rho = sample.rho * select(tail, mix(0.03, 1.0, smoothstep(1.0, 19.0, t)), giant);
    if (rho <= 0.001) { continue; }
    let storm = sample.front;
    var flash = 0.0;
    if (storm_on && storm > 0.24 && rho > 0.025) {
      let cid = vec3i(floor(p / 44.0));
      let cs = _hull_hash_u32(lightning_key ^ u32(cid.x * 73856093) ^ u32(cid.y * 19349663) ^ u32(cid.z * 83492791));
      let period = 2.8 + 4.2 * rand_key(cs, 0u);
      let lt = cam.time / period + rand_key(cs, 1u);
      let dt = fract(lt) * period;
      if (dt < 0.16) {
        let ev = _hull_hash_u32(cs ^ (u32(floor(lt)) * 2654435761u));
        if (rand_key(ev, 2u) < 0.52) {
          let stroke = exp(-abs(dt - 0.025) * 105.0) + 0.52 * exp(-abs(dt - 0.082) * 78.0);
          let bolt = (vec3f(cid) + 0.24 + 0.52 * vec3f(rand_key(ev, 3u), rand_key(ev, 4u), rand_key(ev, 5u))) * 44.0;
          let g = exp(-dot(p - bolt, p - bolt) * 0.013);
          flash = lightning_reach * stroke * (g + 3.2 * g * g * g);
        }
      }
    }
    let color = droplet(sample, planet, light, p / radius, h)
      + vec3f(1.5, 5.2, 16.5) * (flash * storm * (0.24 + 1.45 * rho * rho) * (0.45 + 1.6 * sample.large * sample.large));
    let optical_distance = width * intersection * smoothstep(0.0, 0.51 * size, t + 0.19 * width);
    let absorb = 1.0 - exp(-rho * optical_distance * extinction);
    radiance += transmittance * absorb * color;
    distance_sum += transmittance * absorb * t;
    transmittance *= 1.0 - absorb;
    if (transmittance < 0.008) { break; }
  }
  if (giant) {
    let air = (1.0 - exp(-aerosol * 0.00058 * near_deck)) * volume_share;
    radiance += (sunlit * 0.26 + light.ambient * 0.71) * air * transmittance;
    transmittance *= 1.0 - air;
    let residual = transmittance * (1.0 - smoothstep(0.008, 0.036, transmittance)) * volume_share;
    radiance += residual * (light.ambient + 0.18 * sunlit);
    transmittance -= residual;
  }
  let alpha = 1.0 - transmittance;
  let shaft_fade = 1.0 - smoothstep(layer.x - 1.2, layer.x, cam.height);
  if (!giant && cam.sun_visible > 0.0 && shaft_fade > 0.0 && theta > 0.45) {
    var shafts = 0.0;
    let centre = eye + ray * (0.5 * arc.start);
    let reach_sun = ray * (0.288675 * arc.start);
    for (var k = -1; k <= 1; k += 2) {
      shafts += 0.5 * cloud_shadow(centre + f32(k) * reach_sun, j);
    }
    radiance += sunlit * (cam.sun_visible * shaft_fade * pow(theta, 7.0) * 0.15 * shafts * smoothstep(0.0, 13.0, arc.start) * smoothstep(0.0, 1.2, segment));
  }
  let path = aerial_path(ray, distance_sum / max(alpha, 0.00001));
  let color = mix(radiance, cloud_twilight(radiance, up), orbit) * path.a + alpha * path.rgb;
  let incidence = abs(dot(normalize(eye + ray * arc.start), ray));
  let above = smoothstep(layer.y - 3.5, layer.y + 4.5, cam.height);
  let r_top = r + layer.y;
  let limb_edge = select(sqrt(max(0.0, 1.0 - (r * r) / (r_top * r_top))), 0.22, giant);
  // Keep horizon clouds rich just above the cloud tops; only tuck the outer
  // atmospheric limb inside the planetary disc once climbing into orbit.
  let grazing = mix(1.0, smoothstep(0.02, 0.18, incidence), above);
  let foot = 2.0 * (arc.start + 0.45 * min(arc.first, 39.0)) / (r * cam.focal * cam.view_h);
  let towers = (0.19 + 0.32 * worlds.eddy[j]) * (1.0 - smoothstep(0.004, 0.019, foot));
  let limb = smoothstep(limb_edge * 0.96, limb_edge + select(0.18, 0.22, giant), incidence);
  let weight = mix(grazing, limb * select(1.0, towers, giant), orbit);
  let hit_km = select(arc.start + 0.5 * reach, distance_sum / max(alpha, 0.00001), alpha > 0.01);
  return Volume(weather + vec4f(color, alpha) * (weight * (1.0 - weather.a)),
    vec2f(air.limit.x, mix(hit_km, air.limit.y, weather.a)));
}
struct CloudPixel {
  @location(0) color: vec4f,
  @builtin(frag_depth) depth: f32,
}
// Local ice fog occupies a finite slab. Integrate only the portion in
// front of the eye. A distant disk and a near volume can share a ray.
@fragment
fn fs_ring_mist(in: Screen) -> CloudPixel {
  let j = u32(cam.home);
  let r = worlds.radius[j];
  let eye = cam.normal * (1.0 + cam.height / r);
  let ray = sight(in.q);
  let pole = worlds.pole[j];
  let altitude = dot(eye, pole);
  let rate = dot(ray, pole);
  let slope = select(-1.0, 1.0, rate >= 0.0) * max(0.00001, abs(rate));
  let edges = (vec2f(-0.021, 0.021) - altitude) / slope;
  let start = max(0.0, min(edges.x, edges.y));
  let stop = min(0.44, max(edges.x, edges.y));
  // Return transparent at reversed-Z infinity. A discard alone can
  // leave the lane running all five orbital samples as a helper.
  if (stop <= start) { return CloudPixel(vec4f(0.0), 0.0); }
  let step = (stop - start) * 0.2;
  var column = 0.0;
  for (var k = 0u; k < 5u; k++) {
    let t = start + (f32(k) + 0.5) * step;
    let q = eye + t * ray;
    let h = dot(pole, q);
    let planar = q - pole * h;
    let d = length(planar);
    let tau = density(j, d);
    if (tau <= 0.0) { continue; }
    let angle = kepler(d);
    let uv = planar * cos(angle) - cross(planar, pole) * sin(angle);
    let drift = textureSampleLevel(cells, wrap_smp, uv * 2.76 + pole * (h * 8.5), 1.0 + step * 19.0);
    let eddy = smoothstep(0.26, 0.74, drift.a + 0.28 * (drift.r - 0.5));
    let profile = 1.0 - smoothstep(0.0, 0.021, abs(h));
    column += profile * (0.23 + eddy) * tau * (1.0 - smoothstep(0.06, 0.44, t));
  }
  let sun = normalize(-worlds.pos[j]);
  let light = umbra(j, eye + ray * (start + 2.5 * step), sun);
  let phase = min(6.0, phase_hg(dot(sun, ray), 0.67));
  let ice = mix(worlds.ring_tint[j], worlds.ring_ice[j], worlds.ring_profile[j].z);
  let scatter_ice = ice * (0.048 + light * (0.19 + 0.21 * phase));
  let fade = (1.0 - smoothstep(0.08, 0.2, abs(altitude))) * (1.0 - cam.orbit_lod);
  let opacity = fade * (1.0 - exp(-column * step * 4.72));
  let depth = NEAR / max(NEAR, (start + step * 0.42) * r * dot(ray, cam.forward));
  return CloudPixel(vec4f(scatter_ice * opacity, opacity), depth);
}
fn ray_distance(z: f32, ray: vec3f) -> f32 {
  return NEAR / max(1e-12, z * dot(ray, cam.forward));
}
fn scene_distance(pixel: vec2i, sample: u32, ray: vec3f) -> f32 {
  return ray_distance(textureLoad(scene_depth, pixel, sample), ray);
}
// Keep the real stop for integration. For reconstruction, distinguish
// the giant's continuous pressure surface from both clear sky and any
// foreground ring. Oblique hits on that surface can be kilometres apart.
const PRESSURE_HIT = -1.0;
const FULL_COLUMN = 2048.0;
fn column_stop(stop: f32, arc: CloudArc) -> f32 {
  let end = max(select(WEATHER_REACH, 0.0, cloud_mode == DRY_SKY), arc.start + arc.path + arc.gap);
  if (stop >= end + 0.03) { return FULL_COLUMN; }
  if (cloud_mode == GIANT_DECK && arc.path > 0.0 && stop > arc.start) { return PRESSURE_HIT; }
  return stop;
}
struct Volume {
  @location(0) light: vec4f,
  @location(1) limit: vec2f,
}
fn visible_clouds(ray: vec3f) -> CloudArc {
  if (worlds.cloud_cover[cam.home] <= 0.02) { return CloudArc(); }
  return cloud_interval(ray, worlds.radius[cam.home], cloud_layer(cloud_mode == GIANT_DECK));
}
fn bayer() -> vec2i {
  let phase = i32(history_cam.up.w);
  return vec2i((phase ^ (phase >> 1)) & 1, phase & 1);
}
fn march_uv(in: Screen) -> vec2f {
  let uv = in.q * vec2f(0.5 / cam.aspect, -0.5) + 0.5;
  if (history_cam.up.w < 0.0) { return uv; }
  return uv + (vec2f(bayer()) - 0.5) * history_cam.texel.xy;
}
fn trace_cloud(uv: vec2f, z: f32) -> Volume {
  let ray = sight((uv - 0.5) * vec2f(2.0 * cam.aspect, -2.0));
  let arc = visible_clouds(ray);
  let site = vec2u(uv / history_cam.texel.xy);
  return march_column(ray, ray_distance(z, ray), site, arc, column_deck(ray, arc));
}
@fragment
fn fs_cloud_march(in: Screen) -> Volume {
  let uv = march_uv(in);
  let pixel = vec2i(uv * vec2f(textureDimensions(scene_depth)));
  return trace_cloud(uv, textureLoad(scene_depth, pixel, 0));
}
@fragment
fn fs_cloud_march_single(in: Screen) -> Volume {
  let uv = march_uv(in);
  let pixel = vec2i(uv * vec2f(textureDimensions(single_depth)));
  return trace_cloud(uv, textureLoad(single_depth, pixel, 0));
}
fn near_weather() -> bool {
  let j = u32(cam.home);
  return cloud_weather(j) != 0u && worlds.weather_intensity[j] > 0.01 && cam.height < 14.0;
}
fn depth_tolerance(depth: f32) -> f32 {
  if (cloud_mode == GIANT_DECK || depth == FULL_COLUMN || depth == PRESSURE_HIT) { return 0.001; }
  if (cam.height >= cloud_base_km()) {
    let cap = mix(2.0, 28.0, smoothstep(25.0, 120.0, cam.height));
    return clamp(0.055 * depth, 0.025, cap);
  }
  if (raining(cloud_weather(u32(cam.home)))) { return min(0.004, 0.001 + 0.01 * depth) + 0.0006 * depth; }
  return max(0.001, min(0.025, depth * 0.019)) + 0.0006 * depth;
}
// Clip a longer ray's optical depth before filtering premultiplied light.
// Pressure and full-column markers are categories, never distances.
fn clipped_cloud(light: vec4f, limit: f32, stop: f32, arc: CloudArc) -> vec4f {
  if (limit == PRESSURE_HIT || stop >= limit) { return light; }
  let ends = max(vec2f(0.0), vec2f(stop, limit) - arc.start);
  let paths = min(vec2f(arc.path), min(ends, vec2f(arc.first)) + max(vec2f(0.0), ends - arc.first - arc.gap));
  if (paths.x >= paths.y) { return light; }
  let alpha = 1.0 - pow(max(0.0, 1.0 - light.a), paths.x / paths.y);
  return light * (alpha / max(0.00001, light.a));
}
// Filter every Bayer phase, including the newly marched site.
fn accumulate(in: Screen, z: f32) -> Volume {
  let p = vec2i(in.pos.xy);
  let cell_id = p / 2;
  let fresh_only = history_cam.up.w < 0.0;
  let offset = select((p & vec2i(1)) - bayer(), vec2i(0), fresh_only);
  let center_off = vec2f(p & vec2i(1)) - 0.5;
  let ray = sight(in.q);
  let stop = ray_distance(z, ray);
  let arc = visible_clouds(ray);
  let depth = column_stop(stop, arc);
  let tol = depth_tolerance(depth);
  var lo = vec4f(65504.0);
  var hi = vec4f(0.0);
  var sum = vec4f(0.0);
  var weight = 0.0;
  var hit = 0.0;
  var borrowed = vec4f(0.0);
  var support = 0.0;
  let bound = vec2i(textureDimensions(fresh_light)) - 1;
  for (var i = 0; i < 9; i++) {
    let d = vec2i(i % 3, i / 3) - 1;
    let tap = clamp(cell_id + d, vec2i(0), bound);
    let info = textureLoad(fresh_depth, tap, 0).xy;
    let error = abs(info.x - depth);
    let delta = select(vec2f(2 * d - offset), vec2f(2 * d) - center_off, fresh_only);
    let spatial = exp2(-0.42 * dot(delta, delta));
    let light = textureLoad(fresh_light, tap, 0);
    if (error >= tol) {
      if (stop > arc.start && arc.path > 0.0 && info.x > arc.start) {
        let w = spatial / (1.0 + abs(min(info.x, arc.start + arc.path + arc.gap) - min(stop, arc.start + arc.path + arc.gap)));
        borrowed += w * clipped_cloud(light, info.x, stop, arc);
        support += w;
      }
      continue;
    }
    lo = min(lo, light);
    hi = max(hi, light);
    let w = spatial * (1.0 - smoothstep(0.5 * tol, tol, error));
    sum += light * w;
    hit += info.y * w;
    weight += w;
  }
  var light: vec4f;
  if (weight == 0.0) {
    if (support == 0.0) { return Volume(vec4f(0.0), vec2f(-2.0, 0.0)); }
    light = borrowed / support;
    hit = min(stop, arc.start + 0.5 * arc.first);
    lo = light * 0.5;
    hi = light * 1.5 + vec4f(0.05);
  } else {
    hit /= weight;
    light = sum / weight;
  }
  let v = ray * max(hit, 0.01) + history_cam.delta.xyz;
  let front = dot(v, history_cam.forward.xyz);
  let xy = vec2f(dot(v, history_cam.right.xyz) / history_cam.right.w, -dot(v, history_cam.up.xyz));
  let uv = 0.5 + xy * (0.5 * history_cam.forward.w / max(0.001, front));
  if (!fresh_only && front > 0.0 && all(abs(uv - 0.5) < vec2f(0.5))) {
    let limits = textureGather(0, cloud_limit, linear_smp, uv);
    let old_hit = textureSampleLevel(cloud_limit, linear_smp, uv, 0.0).y;
    let drift = abs(old_hit - length(v)) / (0.15 + 0.24 * hit);
    let trust = select(0.92, 0.78, all(offset == vec2i(0))) * (1.0 - smoothstep(0.4, 1.0, drift));
    if (all(abs(limits - depth) < vec4f(tol)) && drift < 1.0) {
      let old = textureSampleLevel(clouds, linear_smp, uv, 0.0);
      light = mix(light, clamp(old, lo, hi), trust);
    }
  }
  return Volume(light, vec2f(depth, hit));
}
@fragment
fn fs_accumulate(in: Screen) -> Volume {
  let uv = in.q * vec2f(0.5 / cam.aspect, -0.5) + 0.5;
  return accumulate(in, textureLoad(scene_depth, vec2i(uv * vec2f(textureDimensions(scene_depth))), 0));
}
@fragment
fn fs_accumulate_single(in: Screen) -> Volume {
  let uv = in.q * vec2f(0.5 / cam.aspect, -0.5) + 0.5;
  return accumulate(in, textureLoad(single_depth, vec2i(uv * vec2f(textureDimensions(single_depth))), 0));
}
fn reconstruct_cloud(q: vec2f, ray: vec3f, stop: f32) -> vec4f {
  let weather = near_weather();
  if (!weather && stop < cloud_layer(cloud_mode == GIANT_DECK).x - cam.height) { return vec4f(0.0); }
  let arc = visible_clouds(ray);
  if (!weather && (arc.path <= 0.0 || stop <= arc.start)) { return vec4f(0.0); }
  let uv = q * vec2f(0.5 / cam.aspect, -0.5) + 0.5;
  let limits = textureGather(0, cloud_limit, linear_smp, uv);
  let depth = column_stop(stop, arc);
  let error = abs(limits - depth);
  let tolerance = depth_tolerance(depth);
  var c: vec4f;
  if (all(error <= vec4f(0.5 * tolerance))) {
    if (depth == FULL_COLUMN || depth == PRESSURE_HIT) {
      let half = 0.5 / vec2f(textureDimensions(clouds));
      var count = 0.0;
      for (var i = 0u; i < 4u; i++) {
        let at = uv + half * (2.0 * vec2f(f32(i & 1u), f32(i >> 1u)) - 1.0);
        if (all(textureGather(0, cloud_limit, linear_smp, at) == vec4f(depth))) {
          c += textureSampleLevel(clouds, linear_smp, at, 0.0);
          count += 1.0;
        }
      }
      c /= max(1.0, count);
    } else {
      c = textureSampleLevel(clouds, linear_smp, uv, 0.0);
    }
  } else {
    let size = vec2i(textureDimensions(clouds));
    let grid = uv * vec2f(size) - 0.5;
    let f = fract(grid);
    let w = vec4f(1.0 - f.x, f.x, f.x, 1.0 - f.x) * vec4f(f.y, f.y, 1.0 - f.y, 1.0 - f.y);
    let agreement = 1.0 - smoothstep(vec4f(tolerance * 0.5), vec4f(tolerance), error);
    let weight = w * agreement;
    let total = dot(weight, vec4f(1.0));
    let lo = clamp(vec2i(floor(grid)), vec2i(0), size - 1);
    let hi = clamp(vec2i(floor(grid)) + 1, vec2i(0), size - 1);
    let tap = array<vec2i, 4>(vec2i(lo.x, hi.y), hi, vec2i(hi.x, lo.y), lo);
    if (total > 0.001) {
      for (var i = 0u; i < 4u; i++) {
        if (weight[i] > 0.0) { c += textureLoad(clouds, tap[i], 0) * weight[i]; }
      }
      c /= total;
    } else {
      if (arc.path <= 0.0 || stop <= arc.start) {
        // Borrow from the closest valid quarter-res weather tap instead of
        // re-marching 8 3D weather steps per full-resolution Retina silhouette pixel.
        var support = 0.0;
        let reach_stop = min(stop, WEATHER_REACH);
        for (var i = 0u; i < 4u; i++) {
          let lim = limits[i];
          if (lim <= 0.0) { continue; }
          let reach_lim = min(lim, WEATHER_REACH);
          let tap_weight = w[i] / (0.05 + abs(reach_lim - reach_stop));
          var sample = textureLoad(clouds, tap[i], 0);
          if (reach_stop < reach_lim && sample.a > 0.0001) {
            let scaled_a = 1.0 - pow(max(0.0, 1.0 - sample.a), reach_stop / max(0.001, reach_lim));
            sample *= scaled_a / sample.a;
          }
          c += tap_weight * sample;
          support += tap_weight;
        }
        if (support > 0.0) { c /= support; }
      } else {
        // Keep spatial support when all four depths disagree. Never
        // interpolate across a foreground silhouette into the sky.
        var support = 0.0;
        let end = arc.start + arc.path + arc.gap;
        for (var i = 0u; i < 4u; i++) {
          if (limits[i] <= arc.start && limits[i] != PRESSURE_HIT) { continue; }
          let delta = abs(min(limits[i], end) - min(stop, end));
          let tap_weight = w[i] / (1.0 + delta);
          c += tap_weight * clipped_cloud(textureLoad(clouds, tap[i], 0), limits[i], stop, arc);
          support += tap_weight;
        }
        if (support > 0.0) { c /= support; }
      }
    }
  }
  if (cam.submerged > 0.0) { c *= 1.0 - immersion(ray); }
  let dense = smoothstep(0.76, 0.96, c.a);
  return vec4f(c.rgb, mix(c.a, 1.0, dense * 0.88));
}
@fragment
fn fs_cloud_single(in: Screen) -> @location(0) vec4f {
  let ray = sight(in.q);
  let pixel = vec2i(in.pos.xy);
  return reconstruct_cloud(in.q, ray, ray_distance(textureLoad(single_depth, pixel, 0), ray));
}
fn resolve_cloud(q: vec2f, pixel: vec2i) -> vec3f {
  let ray = sight(q);
  var light = vec3f(0.0);
  var c = vec4f(0.0);
  var previous = -1.0;
  for (var i = 0u; i < 4u; i++) {
    let stop = scene_distance(pixel, i, ray);
    if (stop != previous) {
      c = reconstruct_cloud(q, ray, stop);
      previous = stop;
    }
    light += c.rgb + textureLoad(scene_color, pixel, i).rgb * (1.0 - c.a);
  }
  return 0.25 * light;
}
@fragment
fn fs_cloud(in: Screen) -> @location(0) vec4f {
  return vec4f(resolve_cloud(in.q, vec2i(in.pos.xy)), 1.0);
}
