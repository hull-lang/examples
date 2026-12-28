// Orbital rings and distant planets
fn ring_belts(j: u32, u: f32) -> f32 {
  let p = worlds.ring_profile[j];
  let a = p.z * TAU;
  let phase = TAU * p.x * u + a + 0.73 * sin(13.0 * u + a);
  let belts = 0.55 + 0.18 * cos(phase) + 0.21 * sin(phase * 0.37 + a);
  let slope = smoothstep(0.0, 0.042 + 0.165 * p.z, u) * (1.0 - smoothstep(0.79 + 0.17 * p.z, 1.0, u));
  return worlds.density[j] * slope * belts;
}
const RING_EDGE = vec3f(0.0045, 0.0018, 0.0016);
fn division_width(p: vec3f) -> vec3f {
  return p.y * vec3f(1.0, 0.13 + 0.27 * p.z, 0.32 - 0.19 * p.z);
}
// Normal optical depth. Shadows, reflections, moving ice and the
// distant sheet share the same bands and radial divisions.
fn ring_tau(j: u32, q: f32, width: f32) -> f32 {
  if (q <= worlds.inner[j] || q >= worlds.outer[j]) { return 0.0; }
  let u = (q - worlds.inner[j]) / max(0.01, worlds.outer[j] - worlds.inner[j]);
  let h = division_width(worlds.ring_profile[j]);
  let delta = abs(vec3f(u) - worlds.divisions[j]);
  let edge = vec3f(width) + RING_EDGE;
  let gap = 1.0 - (1.0 - smoothstep(h - edge, h + edge, delta)) * min(vec3f(1.0), h / edge);
  return ring_belts(j, u) * (0.14 + 0.86 * gap.x * gap.y * gap.z);
}
fn density(j: u32, q: f32) -> f32 {
  return ring_tau(j, q, 0.0);
}
fn solar(j: u32, n: vec3f, l: vec3f) -> f32 {
  if (worlds.density[j] <= 0.0) { return 1.0; }
  let pole = worlds.pole[j];
  let rate = dot(l, pole);
  let t = -dot(n, pole) * sign(rate) / max(abs(rate), 0.0001);
  if (t <= 0.0) { return 1.0; }
  // Project the stellar disc onto the ring plane, including elongation
  // at grazing incidence. Integrate transmission across its chord. The
  // three weights integrate both area and variance of a circular source.
  let hit = n + l * t;
  let d = length(hit);
  let slope = dot(hit, l) / max(0.0001, d * abs(rate));
  let spread = t * worlds.radius[24] * sqrt(1.0 + slope * slope) / max(1.0, length(worlds.pos[j]));
  if (d < worlds.inner[j] - spread || d > worlds.outer[j] + spread) { return 1.0; }
  let offset = spread * 0.70710678;
  let width = 0.36 * spread / (worlds.outer[j] - worlds.inner[j]);
  let tau = vec3f(ring_tau(j, d - offset, width), ring_tau(j, d, width), ring_tau(j, d + offset, width));
  return dot(exp(-tau / max(0.13, abs(rate))), vec3f(0.25, 0.5, 0.25));
}
fn umbra(j: u32, q: vec3f, sun: vec3f) -> f32 {
  let t = max(0.0, -dot(q, sun));
  let arc = worlds.radius[24] / max(1.0, length(worlds.pos[j]));
  // A grazing ray crosses the absorbing upper atmosphere before the
  // solid limb. Convolve the solar disc with that layer and the pixel.
  let haze = select(0.0, worlds.air_scale_km[j] / worlds.radius[j], has_air(j));
  let pixel = 2.0 * length(center(j) + q * worlds.radius[j]) / (cam.view_h * cam.focal * worlds.radius[j]);
  let half_width = t * arc + 3.7 * haze + 8.0 * pixel;
  let limb = 1.0 + min(72.0 / worlds.radius[j], 7.5 * haze);
  return smoothstep(limb - half_width, limb + half_width, length(q + t * sun));
}
// Material points rotate with their own orbital period. Advect samples
// back along the same trajectories used by the Hull ice particle pool.
fn kepler(d: f32) -> f32 {
  return cam.time * 0.025 / max(0.2, d * sqrt(d));
}
fn ring_point(j: u32, local: vec3f) -> vec3f {
  let pole = worlds.pole[j];
  let a = normalize(cross(pole, vec3f(0.0, 1.0, 0.0)));
  return local.x * a + local.y * pole + local.z * cross(a, pole);
}
struct Globe {
  @builtin(position) clip: vec4f,
  @location(0) radial: vec3f,
  @location(1) p: vec3f,
  @location(2) @interpolate(flat) j: u32,
}
fn sphere(vid: u32, cols: u32) -> vec3f {
  let a = f32(vid % cols) * TAU / f32(cols);
  let b = f32(vid / cols) * TAU / f32(cols);
  return vec3f(sin(b) * cos(a), cos(b), sin(b) * sin(a));
}
// Physical stellar meshes use the same world-space centres, radii and
// reversed depth as the planets. The sky pass contains no solar discs.
fn star_direction(j: u32, n: vec3f, h: f32, index: u32) -> vec3f {
  if (j == u32(cam.home)) {
    if (index == 0u) { return cam.sun; }
    return cam.sun2;
  }
  let p = worlds.pos[24u + index] - worlds.pos[j] - n * (worlds.radius[j] + h);
  return normalize(p);
}
fn irradiance(j: u32, index: u32) -> vec3f {
  if (index == 0u) { return daylight(j) * system_state.power; }
  return system_state.light2 * system_state.power2;
}
fn stellar_tint(j: u32) -> vec3f {
  if (j == 24u) { return system_state.light; }
  return system_state.light2;
}
fn lobe(j: u32) -> vec3f {
  if (j == 24u) { return system_state.lobe_a; }
  return system_state.lobe_b;
}
fn pair_axis(j: u32) -> vec3f {
  return normalize(system_state.sun2_pos) * select(-1.0, 1.0, j == 24u);
}
fn stellar_position(j: u32, q: vec3f) -> vec3f {
  let form = lobe(j);
  let axis = pair_axis(j);
  let stretch = (form.x - 1.0) * dot(axis, q) + form.y;
  return center(j) + worlds.radius[j] * (q + axis * stretch);
}
// The ribbon lands on the deformed photosphere. Express the strike
// in the same unit-sphere frame used by both stellar_position and n.
const STRIKE_LAT = 0.48;
fn stream_strike(sink: u32) -> vec3f {
  let pole = pair_axis(sink);
  let up = normalize(cross(pole, cross(vec3f(0, 1, 0), pole)));
  return pole * sqrt(1.0 - STRIKE_LAT * STRIKE_LAT) + up * STRIKE_LAT;
}
fn spin_axis(key: u32) -> vec3f {
  let y = 1.9 * (rand_key(key, 2u) - 0.5);
  let a = TAU * rand_key(key, 1u);
  let r = sqrt(1.0 - y * y);
  return vec3f(r * cos(a), y, r * sin(a));
}
fn pulsar_spin(key: u32) -> f32 {
  return 0.58 + 0.53 * rand_key(key, 3u);
}
fn dipole(key: u32) -> vec3f {
  let axis = spin_axis(key);
  let a = normalize(cross(axis, vec3f(0, 1, 0)));
  let t = cam.time * pulsar_spin(key) + TAU * rand_key(key, 5u);
  let transverse = a * cos(t) + cross(axis, a) * sin(t);
  let tilt = 0.34 + 0.52 * rand_key(key, 7u);
  return normalize(axis + tilt * transverse);
}
// A single orthonormal frame carries the plasma, spots and loop footpoints.
// Latitudinal shear integrated over elapsed game time would flatten all three.
fn stellar_frame(key: u32) -> mat3x3f {
  let axis = spin_axis(key);
  let east = normalize(cross(axis, vec3f(0, 1, 0)));
  let phase = TAU * rand_key(key, 46u) + cam.time * (0.008 + 0.011 * rand_key(key, 47u));
  let x = east * cos(phase) + cross(axis, east) * sin(phase);
  return mat3x3f(x, cross(axis, x), axis);
}
// Optically thin emission retains the stellar colour at the limb. The
// optically thick upwellings below it approach white at high radiance.
fn spectral_class(j: u32) -> u32 {
  return select(system_state.spectral, system_state.spectral2, j == 25u);
}
fn stellar_plasma(j: u32) -> vec3f {
  let c = stellar_tint(j);
  let blue = smoothstep(0.0, 0.78, c.b - c.r);
  let spectrum = c / max(c.r, max(c.g, c.b));
  return pow(spectrum, mix(vec3f(2.1, 5.8, 6.1), vec3f(3.2, 1.75, 1.12), blue))
    + vec3f(0.012, 0.041, 0.004) * (1.0 - blue);
}
fn body_clip(j: u32, p: vec3f) -> vec4f {
  var clip = project(p);
  if (j != u32(cam.home)) {
    let centre = center(j);
    let r = worlds.radius[j];
    let d = length(centre);
    let z = dot(centre, cam.forward);
    if (z > r && d > 3.0 * r) {
      let axis = vec2f(dot(centre, cam.right), dot(centre, cam.up));
      let shift = clip.xy * vec2f(cam.aspect, 1.0) - axis * (cam.focal * clip.w / z);
      let amount = smoothstep(3.0, select(14.0, 12.0, j >= 24u), d / r);
      let correction = axis * (amount * dot(shift, axis) / (d * (d + z)));
      clip = vec4f(clip.xy - correction / vec2f(cam.aspect, 1.0), clip.zw);
    }
  }
  return clip;
}
@vertex
fn vs_star_body(@builtin(vertex_index) vid: u32, @builtin(instance_index) id: u32) -> Globe {
  let j = 24u + id;
  let n = sphere(vid, 192u);
  let scale = select(1.0, mix(0.042, 1.0, smoothstep(0.10, 0.48, worlds.radius[j] / length(center(j)))), spectral_class(j) == 8u);
  let p = stellar_position(j, n * scale);
  return Globe(body_clip(j, p), n, p, j);
}
@fragment
fn fs_star_body(in: Globe) -> @location(0) vec4f {
  let n = normalize(in.radial);
  let ray = normalize(in.p);
  let axis = pair_axis(in.j);
  let normal = normalize(n + axis * (dot(n, axis) * (1.0 / lobe(in.j).x - 1.0)));
  let mu = saturate(dot(-ray, normal));
  let key = worlds.key[in.j];
  let cls = spectral_class(in.j);
  let giant = cls == 7u;
  let blue = cls == 5u || cls == 6u;
  let scale = select(select(1.0, 1.38, cls == 0u), 0.29, giant) * (0.82 + 0.38 * rand_key(key, 49u));
  let t = cam.time * select(select(1.0, 2.1, cls == 0u), 0.24, giant);
  let p = n * stellar_frame(key) + rand_key(key, 48u);
  let foot = max(0.00001, length(fwidth(p)));
  let lod = log2(foot * f32(textureDimensions(cells).x));
  // The cyclic derivatives form a bounded, divergence-free curl in R³.
  // Never integrate the distortion against the age of the system.
  let curl = sin(p.yzx * 9.7 + 0.37 * t) - cos(p.zxy * 9.7 - 0.31 * t);
  let q = p + 0.013 * curl;
  let flow = textureSampleLevel(cells, wrap_smp, q * 0.93, lod);
  let field = q + (flow.agr - 0.5) * 0.047;
  let network = textureSampleLevel(cells, wrap_smp, field * 2.31 + t * 0.012, lod + 1.23);
  let point = 5.8 * scale * q + 0.15 * flow.agr + 0.085 * network.rag;
  let grad = log2(max(foot * scale * 5.8, length(fwidth(point))) * f32(textureDimensions(cells).x)) - 0.65;
  let boil = textureSampleLevel(cells, wrap_smp, point + vec3f(0.038, -0.032, 0.021) * t, grad);
  let granules = textureSampleLevel(cells, wrap_smp, point.zxy * 2.73 + 0.105 * boil.rga - 0.074 * t, grad + 1.45);
  let hot = 1.0 - smoothstep(0.18, 0.72, foot * scale * 18.0);
  let fine = 1.0 - smoothstep(0.16, 0.68, foot * scale * 48.0);
  // Extra 3rd & 4th SDO-scale solar granulation cascades (sharp mip bias!).
  let grad_sharp = max(0.0, grad - 1.15);
  let fine2 = 1.0 - smoothstep(0.14, 0.62, foot * scale * 125.0);
  let micro = 1.0 - smoothstep(0.10, 0.50, foot * scale * 300.0);
  var cell_detail = 0.0;
  if (fine2 > 0.0) {
    let g3 = textureSampleLevel(cells, wrap_smp, point.yzx * 7.85 + 0.08 * granules.arg + 0.09 * t, grad_sharp + 1.35);
    cell_detail += fine2 * (0.72 * (0.30 - exp(-16.0 * g3.g)) + 1.65 * (g3.r - 0.5));
    if (micro > 0.0) {
      let g4 = textureSampleLevel(cells, wrap_smp, point * 22.4 - 0.11 * t + 0.06 * g3.rga, grad_sharp + 2.45);
      cell_detail += micro * (0.62 * (0.28 - exp(-15.0 * g4.g)) + 1.45 * (g4.r - 0.5));
    }
  }
  let lanes = hot * (0.28 - exp(-15.0 * boil.g)) + fine * (0.42 - exp(-15.0 * granules.g));
  let plume = smoothstep(0.22, 0.78, 0.36 * flow.a + 0.37 * network.a + 0.27 * network.r);
  let convection = 1.28 * lanes + 1.42 * hot * (boil.r - 0.5) + 1.75 * fine * (granules.r - 0.5) + cell_detail;
  let flux = exp2(convection + 1.85 * (plume - 0.5));
  let magnetic = textureSampleLevel(cells, wrap_smp, p.yzx * 0.51 + 0.051 * flow.arg, lod - 0.97);
  // Alpha stores continuous fractal noise. Blue is a discontinuous cell ID.
  let spot_bias = (rand_key(key, 50u) - 0.5) * 0.14;
  let spot = magnetic.a + spot_bias + 0.26 * (network.a - 0.5) + 0.14 * hot * (boil.a - 0.5);
  let streak = mix(network.a, granules.a, fine * 0.61);
  let penumbra = smoothstep(0.63, 0.89, spot + 0.12 * (streak - 0.5));
  let umbra = smoothstep(0.75, 0.98, spot);
  let faculae = (0.42 * smoothstep(0.59, 0.8, spot) + 0.24 * exp(-12.0 * network.g))
    * (1.0 - penumbra) * mu;
  let tint = stellar_tint(in.j);
  let fire = stellar_plasma(in.j);
  let white = select(mix(vec3f(1.0), tint, 0.22), vec3f(1.0, 0.36, 0.065), giant || cls == 0u);
  // Eddington's grey atmosphere gives u = 3/5. At grazing incidence
  // the view samples the cooler surface of each rising granule.
  let eddington = 1.0 - 0.6 * (1.0 - mu);
  let depth = mu * mu;
  let core = saturate(depth * depth * depth * (0.24 + 0.72 * flux) + 0.22 * faculae);
  let limb = pow(mu, select(0.44, 0.65, giant));
  let rim_aa = smoothstep(0.0, 0.055, mu);
  let chromo = mix(fire, vec3f(1.0), 0.55) * (1.45 * pow(1.0 - mu, 4.8) * rim_aa * (0.72 + 0.75 * granules.a));
  let colour = mix(fire, white, core * (1.0 - penumbra)) * mix(vec3f(1.13, 0.62, 0.43), vec3f(1), limb);
  let power = select(select(2.51, 4.35, blue), 0.94, cls == 0u);
  let radiance = ((power * flux + 3.2 * faculae) * limb
    * colour * (1.0 - 0.63 * penumbra) * (1.0 - 0.71 * umbra)) + chromo;
  let home = u32(cam.home);
  let atmo = select(0.0, 1.0 - smoothstep(0.0, 38.0, cam.height), has_air(home));
  var photosphere = mix(radiance, tint * eddington, atmo);
  if (cls == 8u) { photosphere = vec3f(7.2, 10.4, 17.2) * eddington * (0.84 + 0.16 * flux); }
  if (cls == 9u) {
    let pole = abs(dot(dipole(key), n));
    let magnetic_cap = pow(pole, 48.0) + 0.22 * pow(pole, 16.0);
    let veins = (exp(-26.0 * network.g) + 0.65 * exp(-22.0 * granules.g)) * (0.5 + 0.5 * boil.a);
    let crust = vec3f(0.007, 0.015, 0.040) * (0.55 + 0.9 * flux) + vec3f(0.42, 1.18, 2.85) * veins;
    let oval = exp(-abs(pole - 0.92) * 96.0) * (0.65 + 0.55 * flow.a);
    let einstein = vec3f(0.35, 0.95, 2.45) * pow(1.0 - mu, 5.2) * (0.65 + 0.45 * plume);
    let column = crust + vec3f(0.28, 0.96, 2.6) * oval + einstein;
    photosphere = (column + vec3f(22.0, 34.0, 52.0) * magnetic_cap) * eddington;
  }
  if (system_state.star_count >= 2 && in.j <= 25u) {
    let spill = smoothstep(1.0, 1.102, max(system_state.lobe_a.z, system_state.lobe_b.z));
    // Compress the donor's photosphere at the throat as well as the
    // receiving star at impact. Both footprints follow the Roche axes.
    let source = select(25u, 24u, system_state.lobe_a.z > system_state.lobe_b.z);
    let offset = n - select(stream_strike(in.j), pair_axis(in.j), in.j == source);
    let d2 = dot(offset, offset) * (1.24 - 0.69 * plume);
    let splash = 5.1 * exp(-960.0 * d2) + (0.61 + 0.95 * plume) * exp(-119.0 * d2);
    photosphere += vec3f(1.81, 1.18, 0.63) * (spill * splash * (0.84 + 0.36 * granules.a));
  }
  let sun = photosphere * stellar_path(ray);
  let sky = scatter(ray, vec3f(0.0));
  let far = smoothstep(3.0, 13.0, length(in.p) / worlds.radius[in.j]);
  return vec4f((sky + sun * (1.0 + 4.2 * far)) * (1.0 - cam.submerged), 1.0);
}
fn corona_radius(j: u32) -> f32 {
  return streamer_radius(spectral_class(j));
}
@vertex
fn vs_corona(@builtin(vertex_index) vid: u32, @builtin(instance_index) id: u32) -> Globe {
  let j = 24u + id;
  let n = sphere(vid, 192u);
  let axis = pair_axis(j);
  let form = lobe(j);
  let o = -center(j) / worlds.radius[j] - axis * form.y;
  let eye = o + axis * (dot(o, axis) * (1.0 / form.x - 1.0));
  // Reverse winding inside the ellipsoid. The visible chord starts
  // at the eye there, even when the exit lies behind the photosphere.
  let radius = corona_radius(j);
  if (spectral_class(j) >= 8u) { return Globe(HIDDEN, n, o, j); }
  let inside = dot(eye, eye) <= radius * radius;
  let p = stellar_position(j, n * select(radius, -radius, inside));
  var clip = select(body_clip(j, p), project(p), inside);
  if (inside) { clip.z = clip.w; }
  return Globe(clip, n, p, j);
}
// Integrate only the visible chord. Magnetic field lines converge at the
// two footpoints and broaden towards the apex of each prominence.
@fragment
fn fs_corona(in: Globe) -> @location(0) vec4f {
  let axis = pair_axis(in.j);
  let form = lobe(in.j);
  let inverse = axis * (1.0 / form.x - 1.0);
  let ray = normalize(in.p + inverse * dot(in.p, axis));
  let o = -center(in.j) / worlds.radius[in.j] - axis * form.y;
  let eye = o + inverse * dot(o, axis);
  let along = dot(ray, eye);
  let closest = eye - ray * along;
  let impact2 = dot(closest, closest);
  let foot = max(0.0001, length(fwidth(closest)));
  // Once the eye passes the tangent, that limb is behind the camera.
  // Only the gas between the eye and the exit can still emit light.
  let nearest2 = select(impact2, dot(eye, eye), along > 0.0);
  let radius = corona_radius(in.j);
  let outer = radius * radius;
  if (nearest2 <= 0.78 || nearest2 >= outer) { return vec4f(0.0); }
  let half_chord = sqrt(max(0.0, outer - impact2));
  let start = max(-half_chord, along);
  let end = select(half_chord, -sqrt(max(0.0, 1.0 - impact2)), impact2 < 1.0 && start < 0.0);
  let step_len = max(0.0, end - start) * 0.125;
  let key = worlds.key[in.j];
  let frame = stellar_frame(key);
  let origin = closest * frame;
  let direction = ray * frame;
  let seed = rand_key(key, 48u);
  let lod = log2(foot * f32(textureDimensions(cells).x));
  var streamers = 0.0;
  var knots = 0.0;
  for (var i = 0; i < 8; i++) {
    let p = origin + direction * (start + (f32(i) + 0.5) * step_len);
    let h = max(length(p) - 1.0, 0.0);
    let dir = normalize(p);
    // Radial magnetic solar-wind plumes: stretched outward along field lines,
    // using smooth fBM (cells.a/r) instead of Voronoi cell walls (cells.g).
    let swirl = 0.14 * h * sin(dir.yzx * 4.5 + 0.14 * cam.time);
    let q = dir + swirl + seed;
    let radial_phase = vec3f(0.06 * h - 0.018 * cam.time);
    let field = textureSampleLevel(cells, wrap_smp, q * 1.15 + radial_phase, lod + 0.6);
    let plume = textureSampleLevel(cells, wrap_smp, q * 2.45 + 0.18 * field.arg + radial_phase * 1.8, lod + 1.4);
    let ray_band = pow(smoothstep(0.28, 0.84, 0.58 * field.a + 0.42 * plume.a), 1.8);
    let inner_glow = exp(-h * 38.0) * 1.4 + exp(-h * 22.0);
    let outer_fall = exp(-h * 14.5) * (1.0 - smoothstep(0.12, radius - 1.0, h));
    streamers += outer_fall * (0.26 * inner_glow + 0.72 * ray_band);
    knots += inner_glow * outer_fall * ray_band * smoothstep(0.45, 0.85, plume.r);
  }
  let angular = worlds.radius[in.j] / max(1.0, length(center(in.j)));
  let resolved = smoothstep(0.008, 0.06, angular);
  let air = stellar_path(ray);
  let fire = stellar_plasma(in.j);
  let white = mix(stellar_tint(in.j), vec3f(1.0), 0.67);
  let visible = smoothstep(0.92, 1.02, nearest2) * (1.0 - smoothstep(outer - 0.22, outer, nearest2));
  let gas = (fire * (1.45 * streamers) + white * (1.45 * knots)) * step_len * resolved;
  return vec4f(gas * air * (visible * (1.0 - cam.submerged)), 0.0);
}
// Closed flux tubes anchored below the photosphere. Reversed depth
// hides their far side, including the ends of both legs.
struct Prominence {
  @builtin(position) clip: vec4f,
  @location(0) section: vec3f,
  @location(1) direction: vec3f,
  @location(2) phase: vec2f,
  @location(3) light: vec3f,
  @location(4) @interpolate(flat) pulsar: u32,
}
@vertex
fn vs_prominence(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> Prominence {
  let j = 24u + inst / 96u;
  let r = worlds.radius[j];
  let origin = center(j);
  let angle = r / max(1.0, length(origin));
  let pixels = 0.5 * angle * cam.focal * cam.view_h;
  let i = inst % 96u;
  let cls = spectral_class(j);
  let pulsar = cls == 9u;
  let atmosphere = select(1.0 - smoothstep(0.0, 40.0, cam.height), 0.0,
    cam.home >= 24 || worlds.climate[cam.home] == 5u);
  let resolved = smoothstep(34.0, 132.0, pixels) * smoothstep(0.039, 0.19, angle) * (1.0 - atmosphere);
  let key = _hull_hash_u32(worlds.key[j] ^ (select(i / 2u, i, pulsar) + 119u));
  let cycle = cam.time * select(0.16 + 0.23 * rand_key(key, 3u), 0.43 + 0.61 * rand_key(key, 3u), pulsar) + TAU * rand_key(key, 4u);
  let eruption = smoothstep(select(-0.78, 0.55, cls == 0u), 0.65, sin(cycle));
  if (cls == 8u || resolved <= 0.0 || select(eruption <= 0.0, i >= 16u, pulsar)) {
    var hidden: Prominence;
    hidden.clip = HIDDEN;
    return hidden;
  }
  let u = f32(vid / 10u) / 28.0;
  let b = f32(vid % 10u) * TAU / 10.0;
  let section = vec2f(cos(b), sin(b));
  var middle: vec3f;
  var normal: vec3f;
  var axis: vec3f;
  var size: vec2f;
  var emission: vec3f;
  if (pulsar) {
    // 16 thin symmetric polar-tapered dipole lines; fade edge-on front-crossing arcs.
    let pole = dipole(worlds.key[j]);
    let layer = i / 8u;
    let ring_i = i % 8u;
    let azimuth = TAU * (f32(ring_i) / 8.0 + 0.0625 * f32(layer) + 0.02 * rand_key(key, 1u));
    let spin = spin_axis(worlds.key[j]);
    let east = normalize(cross(spin, pole));
    let across = east * cos(azimuth) + cross(pole, east) * sin(azimuth);
    let shell = select(1.52, 2.28, layer == 1u) + 0.28 * rand_key(key, 2u) + 0.04 * sin(cycle);
    let start = asin(sqrt(0.97 / shell));
    let theta = mix(start, 3.14159265 - start, u);
    let radial = pole * cos(theta) + across * sin(theta);
    let tangent = pole * -sin(theta) + across * cos(theta);
    axis = cross(pole, across);
    normal = normalize(radial * sin(theta) - tangent * (2.0 * cos(theta)));
    middle = radial * (shell * sin(theta) * sin(theta));
    let face_on = smoothstep(0.32, 0.72, abs(dot(normalize(axis), normalize(origin))));
    let taper = pow(sin(theta), 1.55);
    size = vec2f(select(0.009, 0.013, layer == 1u) * taper);
    let col = mix(vec3f(0.32, 1.05, 2.45), vec3f(0.62, 0.72, 2.25), f32(layer) * 0.55 + 0.35 * rand_key(key, 7u));
    emission = col * (0.28 + 0.34 * rand_key(key, 6u)) * face_on;
  } else {
    let frame = stellar_frame(worlds.key[j]);
    let root = spin_axis(key);
    let radial = frame * root;
    let across = frame * bearing(root, rand_key(key, 10u) * TAU);
    axis = cross(radial, across);
    let strand = f32(i & 1u);
    let span = 0.058 + 0.095 * rand_key(key, 5u);
    let rise = select(0.95, 1.48, cls >= 5u || cls == 0u) * span * (0.72 + 0.65 * rand_key(key, 7u)) * (0.62 + 0.38 * eruption);
    let theta = u * 3.14159265;
    let x = cos(theta);
    let y = sin(theta);
    let twist = (0.042 + strand * 0.038) * sin(2.0 * theta - 0.55 * cycle + strand * 1.9);
    let foot = normalize(radial + span * (across * x + axis * (twist + 0.07 * strand)));
    middle = foot * (0.988 + rise * y * (1.0 - 0.12 * strand));
    normal = normalize(across * (rise * x) + radial * (span * y));
    size = vec2f(0.014 + 0.011 * rand_key(key, 6u), 0.018) * (0.38 + 0.88 * y);
    emission = stellar_plasma(j) * eruption * select(1.85, 3.8, cls == 0u) * (0.78 + 0.58 * rand_key(key, 9u) - 0.32 * strand);
  }
  let p = stellar_position(j, middle + normal * (size.x * section.x) + axis * (size.y * section.y));
  let visit = vec2f(dot(p, normal), dot(p, axis)) / size;
  let direction = visit * inverseSqrt(max(0.00001, dot(visit, visit)));
  return Prominence(body_clip(j, p), vec3f(section, 0.0), vec3f(direction, 0.0),
    vec2f(u, cycle), emission * resolved * (1.0 - cam.submerged), u32(pulsar));
}
@fragment
fn fs_prominence(in: Prominence) -> @location(0) vec4f {
  let t = in.phase.y;
  let v = normalize(in.direction);
  let across = in.section - v * dot(in.section, v);
  let distance = dot(across, across);
  let u = in.phase.x;
  let fade = 1.0 - smoothstep(0.32, 0.90, distance);
  if (in.pulsar == 1u) {
    let pulse = 0.28 + 0.72 * pow(0.5 + 0.5 * cos(18.0 * u - t * 5.2), 4.0);
    let curtain = smoothstep(0.015, 0.14, min(u, 1.0 - u));
    let field = (0.78 * exp(-18.0 * distance) + 0.22 * exp(-5.5 * distance)) * fade;
    return vec4f(in.light * (pulse * field * curtain * 0.55), 0.0);
  }
  let knots = cell(vec3f(u * 1.45 - 0.19 * t, across.xy * 0.42 + 0.07 * t));
  let wisps = cell(vec3f(across.xy * 0.92, u * 3.8 - t * 0.41) + knots.aar * 0.24);
  let current = smoothstep(0.28, 0.68, 0.52 * knots.a + 0.48 * wisps.a);
  let sheath = exp(-6.8 * distance) * (0.14 + 0.95 * current * current);
  let thread = exp(-18.0 * abs(wisps.a - 0.55)) * exp(-7.5 * distance) * 0.65;
  let glow = in.light * sheath + mix(in.light, vec3f(length(in.light)), 0.34) * thread;
  return vec4f(glow * fade * smoothstep(0.0, 0.16, min(u, 1.0 - u)), 0.0);
}
// A stream follows the saddle, then curves in the orbital plane on
// its way into the primary's well. The nozzle pinches at L1. Knots
// accelerate towards the receiver along the same path in world space.
struct Stream {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) tint: vec3f,
  @location(2) energy: f32,
}
@vertex
fn vs_stream(@builtin(vertex_index) vid: u32) -> Stream {
  let a = system_state.lobe_a;
  let b = system_state.lobe_b;
  let strength = smoothstep(1.0, 1.102, max(a.z, b.z));
  let source = select(25u, 24u, a.z > b.z);
  let sink = 49u - source;
  let sep = length(system_state.sun2_pos);
  let axis = pair_axis(source);
  let down = normalize(cross(axis, cross(vec3f(0, 1, 0), axis)));
  let saddle = sep * select(1.0 - system_state.l1, system_state.l1, source == 24u);
  let r = worlds.radius[source];
  let end = worlds.radius[sink];
  let start = r * (lobe(source).x + lobe(source).y);
  let t = f32(vid / 2u) / 128.0;
  let strike = stellar_position(sink, stream_strike(sink));
  let stop = dot(strike - center(source), axis);
  let s = mix(start, stop, t);
  let u = saturate((s - saddle) / max(1.0, stop - saddle));
  let drift = end * u * u * (STRIKE_LAT + 1.22 * (1.0 - u)) + sep * 0.14 * sin(t * 3.14159265) * (1.0 - 0.4 * u);
  let nozzle = (s - saddle) / sep;
  let axis_p = center(source) + axis * s + down * drift;
  let across = normalize(cross(axis, axis_p));
  let channel = sep * (0.016 + max(0.024 * nozzle, -0.055 * nozzle)) + min(r, end) * 0.068;
  let width = mix(mix(0.055 * r, channel, smoothstep(0.0, 0.27, t)), 0.048 * end, smoothstep(0.58, 1.0, u));
  let edge = f32(vid & 1u) * 2.0 - 1.0;
  let p = axis_p + across * (edge * width);
  let cold = stellar_tint(source) * vec3f(0.36, 0.69, 1.17);
  let hot = stellar_tint(sink) * vec3f(1.7, 0.723, 0.246);
  let color = mix(cold, hot, smoothstep(0.31, 0.95, t));
  let pixel_size = r * cam.focal * cam.view_h / (2.0 * length(p));
  let fade = 1.0 + 0.74 * u * u + 1.52 * exp(-9.0 * t);
  let gain = strength * fade * smoothstep(8.0, 45.0, pixel_size) * (1.0 - cam.submerged);
  return Stream(project(p), vec2f(t, edge), color, gain);
}
@fragment
fn fs_stream(in: Stream) -> @location(0) vec4f {
  let u = in.uv.x;
  let flow = sqrt(0.041 + u) * 4.8 - cam.time * 0.77;
  let gas = detail(vec2f(flow * 0.17, in.uv.y * 0.41), 0.31);
  let shift = 0.16 * sin(flow * 4.81) * u + 0.18 * (gas.r - 0.5);
  let x = in.uv.y - shift;
  let strand = detail(vec2f(flow * 0.37, x * 0.66 + gas.g * 0.13), 0.62);
  let filament = exp(-18.0 * x * x) * (0.36 + 1.45 * strand.r);
  let mantle = exp(-4.2 * x * x) * (0.68 * gas.r + strand.g * 0.34);
  let emission = (filament + mantle) * (0.17 + 0.81 * gas.g) * (1.0 - smoothstep(0.65, 0.99, abs(in.uv.y)));
  return vec4f(in.tint * emission * in.energy, 0.0);
}
// A tilted magnetic dipole sweeps a pair of antipodal cones. Evaluate
// their transverse density and the direction-dependent lighthouse flash.
struct Jet {
  @builtin(position) clip: vec4f,
  @location(0) p: vec3f,
  @location(1) normal: vec3f,
  @location(2) height: f32,
  @location(3) @interpolate(flat) axis: vec3f,
}
@vertex
fn vs_star_jet(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> Jet {
  let j = 24u + inst / 2u;
  if (spectral_class(j) != 9u) { return Jet(HIDDEN, vec3f(0.0), vec3f(0.0), 0.0, vec3f(0.0)); }
  let axis = dipole(worlds.key[j]) * select(1.0, -1.0, (inst & 1u) == 1u);
  let side = normalize(cross(spin_axis(worlds.key[j]), axis));
  let a = f32(vid / 2u) * (TAU / 32.0);
  let normal = side * cos(a) + cross(axis, side) * sin(a);
  let h = f32(vid & 1u) * 28.0;
  let local = axis * (0.985 + h) + normal * (0.032 + 0.062 * h);
  let p = center(j) + worlds.radius[j] * local;
  return Jet(body_clip(j, p), p, normal, h, axis);
}
@fragment
fn fs_star_jet(in: Jet) -> @location(0) vec4f {
  let ray = normalize(in.p);
  let side = cross(in.axis, ray);
  let x = dot(side, in.normal) / max(0.001, length(side));
  let h = in.height;
  let plasma = cell(vec3f(in.normal.xy * 0.72, h * 0.095 - cam.time * 0.55));
  let edge = pow(saturate(1.0 - abs(x)), 1.85);
  let phase = h * 2.4 - cam.time * 5.2 + 2.0 * plasma.a;
  let twist = 0.22 * sin(phase) * smoothstep(0.0, 3.2, h);
  let w = x + (plasma.a - 0.5) * 0.18;
  let strands = vec2f(w - twist, w + twist);
  let spine = exp(-x * x * 125.0) * (1.1 + 1.3 * plasma.a);
  let core = dot(exp(-strands * strands * 54.0), vec2f(0.85, 0.55)) * (0.25 + 1.8 * plasma.a * plasma.a);
  let knots = pow(0.5 + 0.5 * sin(h * 1.95 - cam.time * 5.8 + 1.8 * plasma.r), 8.0) * exp(-x * x * 28.0);
  let sheath = exp(-x * x * 9.5) * edge;
  let flash = 1.0 + 7.5 * pow(saturate(dot(-ray, in.axis)), 24.0);
  let beam = (1.0 - smoothstep(0.0, 28.0, h)) * flash * edge / (1.0 + 0.34 * h);
  let spot = exp(-h * 4.4 - x * x * 6.5);
  let light = vec3f(2.4, 4.4, 7.6) * spine + vec3f(0.95, 2.4, 5.2) * (core + 2.2 * knots)
    + vec3f(0.24, 0.62, 1.85) * sheath * (0.32 + 0.68 * plasma.a)
    + vec3f(6.5, 11.5, 19.0) * spot;
  return vec4f(light * beam * (1.0 - cam.submerged), 0.0);
}
struct Disk {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) approach: f32,
  @location(2) @interpolate(flat) halo: u32,
}
// Turbulent relativistic MHD accretion disk (halo=0) + crisp lensed Einstein ring (halo=1).
@vertex
fn vs_disk(@builtin(vertex_index) vid: u32, @builtin(instance_index) id: u32) -> Disk {
  let j = 24u + (id & 1u);
  let halo = id >> 1u;
  if (spectral_class(j) != 9u || j >= 24u + u32(system_state.star_count)) {
    return Disk(HIDDEN, vec2f(0.0), 0.0, 0u);
  }
  let axis = spin_axis(worlds.key[j]);
  let toward = -normalize(center(j));
  var a = normalize(cross(axis, vec3f(0, 1, 0)));
  var b = cross(axis, a);
  var extent = 5.6;
  if (halo == 1u) {
    a = normalize(cross(toward, axis));
    b = normalize(cross(toward, a));
    extent = 1.65;
  }
  let uv = (vec2f(f32(vid & 1u), f32(vid >> 1u)) * 2.0 - 1.0) * extent;
  let p = center(j) + worlds.radius[j] * (uv.x * a + uv.y * b);
  return Disk(body_clip(j, p), uv, dot(toward, b * uv.x - a * uv.y), halo);
}
fn disk_stream(uv: vec2f, r: f32, age: f32, lod: f32) -> f32 {
  let shear = 1.85 / (r * sqrt(r)) - 0.22;
  let angle = 0.42 * cam.time + shear * age - 6.8 * log(r);
  let axis = mat2x2f(cos(angle), -sin(angle), sin(angle), cos(angle)) * (uv / r);
  let broad = detail(axis * 0.24 + vec2f(r * 0.48, 0.127), lod);
  let curl = detail(axis * 0.52 + vec2f(r * 1.45, 0.07) + broad.rg * 0.26, lod + 0.55);
  let threads = detail(axis * 1.15 + vec2f(r * 3.4, 0.32) + curl.gr * 0.19, lod + 1.25);
  let lanes = smoothstep(0.28, 0.78, 0.30 * broad.r + 0.38 * curl.g + 0.32 * threads.g);
  let knots = pow(saturate(threads.r * curl.r * 1.9), 2.4);
  return 0.015 + 2.2 * lanes * lanes * (0.45 + 1.35 * broad.r) + 1.6 * knots;
}
@fragment
fn fs_disk(in: Disk) -> @location(0) vec4f {
  let r = max(0.1, length(in.uv));
  let lod = max(0.0, log2(max(1.0, length(fwidth(in.uv)) * 180.0)) - 0.6);
  if (in.halo == 1u) {
    if (r < 1.01 || r > 1.62) { discard; }
    let ring = exp(-pow((r - 1.14) * 26.0, 2.0)) * 0.72 + exp(-pow((r - 1.24) * 11.0, 2.0)) * 0.16;
    let glow = mix(vec3f(0.32, 0.85, 2.1), vec3f(0.85, 1.35, 2.3), smoothstep(1.32, 1.12, r));
    return vec4f(glow * ring * (1.0 - cam.submerged), 0.0);
  }
  if (r < 1.22 || r > 5.5) { discard; }
  let t = fract(cam.time / 8.0) - 0.5;
  let a = disk_stream(in.uv, r, 8.0 * t, lod);
  let b = disk_stream(in.uv, r, 8.0 * (fract(t) - 0.5), lod);
  let density = mix(a, b, smoothstep(0.0, 0.5, abs(t)));
  let fall = smoothstep(1.24, 1.46, r) * (1.0 - smoothstep(2.1, 5.45, r));
  let isco = exp(-pow((r - 1.30) * 16.0, 2.0)) * 0.92;
  let speed = clamp(in.approach / (r * sqrt(r)), -1.0, 1.0);
  let radial_t = 1.0 - smoothstep(1.32, 4.4, r);
  let cool = mix(vec3f(0.82, 0.14, 0.03), vec3f(1.55, 0.78, 0.24), radial_t);
  let hot = mix(cool, vec3f(0.45, 1.18, 2.35), smoothstep(-0.25, 0.75, speed) * (0.45 + 0.55 * radial_t));
  let plasma = mix(hot, vec3f(1.15, 1.65, 2.55), exp(-pow((r - 1.32) * 5.2, 2.0)) * 0.68);
  let doppler = sqrt(1.0 - 0.25 * 0.25 / r) / (1.0 - 0.25 * speed);
  let flux = (fall * density + isco) * doppler * doppler * doppler * (0.045 + 1.05 / (r * r));
  return vec4f(plasma * flux * (1.0 - cam.submerged), 0.0);
}
@vertex
fn vs_body(@builtin(vertex_index) vid: u32, @builtin(instance_index) j: u32) -> Globe {
  let r = worlds.radius[j];
  if (r == 0.0 || (j == u32(cam.home) && cam.orbit_lod < 1.0 && worlds.climate[j] != 7u)) {
    return Globe(HIDDEN, vec3f(0.0), vec3f(0.0), j);
  }
  let centre = center(j);
  if (j != u32(cam.home)) {
    let z = dot(centre, cam.forward);
    if (z < -r || r * cam.focal * cam.view_h < z * 1.1) { return Globe(HIDDEN, vec3f(0.0), vec3f(0.0), j); }
  }
  let n = sphere(vid, 96u);
  let inside = j == u32(cam.home) && worlds.climate[j] == 7u;
  let deck = select(0.0, -12.0 * (1.0 - smoothstep(36.0, 126.0, cam.height)), inside);
  let p = centre + n * (r + deck);
  return Globe(body_clip(j, p), n, p, j);
}
struct GiantField {
  color: vec3f,
  activity: f32,
  emission: vec3f,
}
// The phase of each vortex is fixed to a body-local rotating frame.
// Deflect a 3D tracer around each oval, including across the longitude seam.
fn giant_field(j: u32, n: vec3f, foot: f32) -> GiantField {
  let key = worlds.key[j];
  let pole = worlds.pole[j];
  let east = normalize(cross(pole, vec3f(0, 1, 0)));
  let north = cross(east, pole);
  let spin = cam.time * (0.0011 + rand_key(key, 71u) * 0.0012);
  let lon = vec2f(dot(n, east), dot(n, north));
  let p = mat2x2f(cos(spin), -sin(spin), sin(spin), cos(spin)) * lon;
  let lat = dot(n, pole);
  let temp = worlds.equilibrium_k[j];
  let methane = (key & 3u) == 1u;
  let pearl = smoothstep(145.0, 175.0, temp) * (1.0 - smoothstep(290.0, 350.0, temp));
  let contrast = 0.49 * worlds.band_contrast[j];
  let eddy = worlds.eddy[j];
  let heat = worlds.thermal_glow[j];
  let frequency = worlds.band_freq[j];
  let hex = worlds.polar_hex[j];
  let width = max(0.0001, foot);
  let fine = 1.0 - smoothstep(0.003, 0.023, width);
  let lod = log2(width * f32(textureDimensions(cells).x));
  var b = vec3f(p.x, lat, p.y);
  var cyclone = 0.0;
  var eye = 0.0;
  var walls = 0.0;
  for (var i = 0u; i < worlds.storm_count[j]; i++) {
    let seed = _hull_hash_u32(key ^ (1239u + i));
    let angle = TAU * (rand_key(key, 73u) + 0.381966 * f32(i) + 0.089 * rand_key(seed, 1u));
    let axis = vec2f(cos(angle), sin(angle));
    let tangent = vec2f(-axis.y, axis.x);
    let y = (2.0 * rand_key(seed, 2u) - 1.0) * 0.703;
    let extent = 0.071 + 0.147 * rand_key(seed, 3u);
    let size = extent * vec2f(1.0, (0.36 + 0.45 * rand_key(seed, 4u)) * sqrt(1.0 - y * y));
    let v = vec2f(dot(p, tangent), lat - y) / size;
    let r2 = dot(v, v);
    if (r2 > 3.24 || dot(p, axis) <= 0.0) { continue; }
    let r = sqrt(r2);
    let weight = 1.0 - smoothstep(0.62, 1.8, r);
    let twist = (3.9 + 5.2 * eddy) * exp(-0.94 * r2) * weight * sign(y);
    let arm = mat2x2f(cos(twist), sin(twist), -sin(twist), cos(twist)) * v;
    let warp = (arm - v) * size;
    b += vec3f(tangent.x * warp.x, warp.y, tangent.y * warp.x);
    let opacity = weight * (0.41 + 0.59 * rand_key(seed, 5u));
    let spiral = 0.5 + 0.5 * sin(arm.x * 9.4 + arm.y * 4.8 + 9.7 * r);
    eye += opacity * (1.0 - smoothstep(0.28, 0.97, r));
    cyclone += opacity * (spiral - 0.42);
    walls += opacity * exp(-16.0 * (r - 0.89) * (r - 0.89));
  }
  // Zonal shear rolls the long cloud tracers into Kelvin-Helmholtz curls.
  // A zero-frequency methane haze has no imposed belt pattern.
  let phase = TAU * rand_key(key, 84u);
  let zonal = smoothstep(0.0, 5.0, frequency);
  let band = b.y * frequency + zonal * (0.77 * sin(13.2 * b.y + phase) + 0.48 * sin(7.8 * b.y - phase));
  let shear = (0.009 + 0.052 * eddy) * sin(band + 0.5 * sin(0.74 * band + 0.028 * cam.time));
  let uv = b + vec3f(b.z, 0.0, -b.x) * shear + rand_key(key, 16u);
  let broad = textureSampleLevel(cells, wrap_smp, uv * vec3f(0.96, 2.1, 0.96), lod + 0.42);
  let curl = (broad.arg - 0.5) * (0.081 + 0.55 * eddy);
  let filaments = textureSampleLevel(cells, wrap_smp, uv.yzx * vec3f(6.3, 1.8, 1.8) + curl, lod + 1.93);
  let foam = textureSampleLevel(cells, wrap_smp,
    uv.zxy * vec3f(7.0, 7.0, 17.0) + eddy * 0.57 * (filaments.gar - 0.5), lod + 3.21);
  let turbulence = 2.91 * (broad.a - 0.5) + 1.74 * (filaments.a - 0.5) + 0.93 * (foam.r - 0.5) * fine;
  let wave = band + eddy * (turbulence * (0.58 + 0.83 * broad.g) + 3.75 * cyclone);
  let ribbons = 0.22 * sin(wave * 2.34 + phase) + 0.13 * sin(wave * 5.3 + turbulence) * fine;
  let belt = zonal * (0.34 * sin(wave) + 0.18 * cos(wave * 0.49) + ribbons + 0.078 * sin(0.212 * wave - phase));
  let froth = 0.37 * (broad.r - 0.5) + 0.36 * (filaments.a - 0.5) + 0.26 * (foam.r - 0.5) * fine;
  let cells_light = eddy * (froth + 0.57 * cyclone + 0.47 * walls);
  let level = 0.43 + 1.32 * contrast * belt + cells_light + 0.091 * cos(3.4 * lat);
  var lab = mix(worlds.giant_lo[j], worlds.giant_hi[j], saturate(level));
  let oval = select(contrast + 0.42 * pearl, 0.33, methane) * eye;
  lab.x += 0.086 * eddy * turbulence + 0.19 * contrast * belt - 0.32 * oval + 0.19 * pearl * (walls + cyclone);
  lab.z -= 0.023 * pearl * smoothstep(0.45, 0.97, level);
  lab.y += 0.099 * oval * contrast + 0.036 * contrast * (0.5 - level);
  // Stretch before rotating the air column. Each latitude now cuts
  // through different longitudes of the volume, even on a still planet.
  // Shear the upper wisps with the lower deck without a longitude seam.
  let stratum = uv * vec3f(0.81, 16.7, 0.81);
  let shift = 0.14 * sin(36.2 * b.y + phase) + 0.071 * sin(79.3 * b.y - phase + broad.a);
  let wind = vec3f(0.24 * broad.a + shift * b.z, 0.076 * filaments.a, 0.18 * broad.r - shift * b.x);
  let cirrus = textureSampleLevel(cells, wrap_smp, XYZ * (stratum + wind) + 0.17 * curl, lod + 3.1);
  let haze_ice = smoothstep(0.63, 0.83, cirrus.a * 0.68 + 0.32 * cirrus.r) * fine;
  lab.x += select(0.054 * (1.0 - eddy) * haze_ice, 0.192 * haze_ice, methane);
  // Rayleigh-blue giants have little condensate. Lift the illuminated
  // ridges of the existing jets while preserving the deep cobalt troughs.
  let clear = select(smoothstep(290.0, 350.0, temp) * (1.0 - smoothstep(763.0, 937.0, temp)), 0.0, methane);
  lab.x += clear * (0.044 + 0.093 * belt + 0.037 * turbulence + 0.068 * haze_ice);
  // Signed distance to the rotating north-polar Rossby jet (4..8 polygon sides per giant).
  let radius = length(p);
  let jet = smoothstep(0.74, 0.92, lat) * (0.21 * eddy + 0.91 * hex);
  if (jet > 0.0) {
    let angle = phase + 7.1 * exp(-5.7 * radius) + 0.013 * cam.time;
    let swirl = mat2x2f(cos(angle), sin(angle), -sin(angle), cos(angle)) * p;
    let spiral = textureSampleLevel(cells, wrap_smp, vec3f(swirl * 3.4, lat * 0.94), lod + 2.4);
    let roll = (spiral.a - 0.5) + 0.43 * (filaments.a - 0.5) + 0.14 * (foam.r - 0.5);
    let sides = floor(4.0 + 5.0 * rand_key(key, 86u));
    let sector = TAU / sides;
    let theta = atan2(p.y, p.x) + phase * 0.25;
    let facets = radius * cos(fract(theta / sector + 0.5) * sector - 0.5 * sector) / cos(0.5 * sector);
    let jet_r = 0.20 + 0.12 * rand_key(key, 87u);
    let cap = mix(radius, facets, hex * 0.88) + roll * 0.034;
    let rim = exp(-68.0 * abs(cap - jet_r)) - 0.5 * exp(-63.0 * abs(cap - (jet_r + 0.027)));
    let basin = 1.0 - smoothstep(jet_r - 0.065, jet_r + 0.021, cap);
    let polar_eye = exp(-525.0 * radius * radius);
    let front = 0.39 * sin(98.0 * cap + 1.58 * roll) + 0.23 * sin(165.0 * cap + 5.4 * roll);
    lab.x += jet * (0.129 * rim + 0.075 * front + (0.318 * roll - 0.13) * basin - 0.31 * polar_eye);
    lab.z -= jet * (basin * (0.104 + 0.17 * roll) + 0.029 * front);
  }
  lab.x += hex * (0.022 * sin(band * 2.86 + turbulence * 0.52) + 0.034 * sin(band * 0.44));
  lab.z -= hex * (0.018 + 0.022 * (1.0 - abs(lat)));
  let albedo = lab_rgb(lab);
  let sun = normalize(-worlds.pos[j]);
  let light = dot(sun, n);
  let day = smoothstep(-0.13, 0.21, light);
  var emission = vec3f(0.0);
  if (heat > 0.0) {
    // Silicate clouds open along shear fractures. A faster equatorial
    // chevron carries heat beyond the terminator into the night hemisphere.
    let dawn = vec2f(dot(sun, east), dot(sun, north));
    let noon = dawn * inverseSqrt(max(0.0001, dot(dawn, dawn)));
    let drift = 1.67 + 0.29 * sin(0.11 * cam.time + phase) - 2.37 * sqrt(lat * lat + 0.0007);
    let flow = dot(lon, mat2x2f(cos(drift), sin(drift), -sin(drift), cos(drift)) * noon);
    let bow = exp(-15.0 * lat * lat) * smoothstep(0.79, 1.0, flow - 0.091 * turbulence);
    let faults = smoothstep(0.54, 0.88, broad.a + 0.25 * (filaments.a - 0.5) * fine) * (0.42 + 0.58 * fine * exp(-3.2 * filaments.g));
    let fissure = faults * faults * smoothstep(0.35, 0.72, broad.a + 0.18 * filaments.r * fine);
    let mantle = 0.003 + 0.024 * broad.r + 3.4 * fissure + bow * (0.063 + 0.35 * broad.a + 0.5 * faults);
    let fire = mix(vec3f(0.87, 0.033, 0.004), vec3f(3.73, 1.15, 0.13), saturate(mantle * heat));
    emission = fire * mantle * heat * (1.29 - 0.77 * day);
  }
  let discharge = 0.5 + 0.5 * sin(cam.time * 2.91 + TAU * broad.b);
  let flash = smoothstep(0.977, 1.0, discharge) * smoothstep(0.73, 0.94, broad.r);
  let storm_bolt = mix(vec3f(0.22, 0.36, 0.66), worlds.air[j] * 0.72 + worlds.haze[j] * 0.44, 0.65);
  emission += (1.0 - day) * flash * worlds.weather_intensity[j] * storm_bolt;
  let activity = saturate(0.39 * level + 0.61 * lab.x + 0.46 * walls + 0.29 * eye);
  return GiantField(albedo * (1.0 - 0.58 * heat), activity, emission);
}
fn deck_tint(field: GiantField) -> vec4f {
  return vec4f(0.038 + 1.17 * field.color, field.activity);
}
fn giant_belts(j: u32, n: vec3f, field: GiantField) -> vec3f {
  var direct = vec3f(0.0);
  for (var k = 0u; k < u32(system_state.star_count); k++) {
    let sun = star_direction(j, n, 9.0, k);
    let lit = max(0.0, dot(sun, n)) * solar(j, n, sun);
    direct += irradiance(j, k) * beam(j, n, sun, 9.0) * (1.39 * lit);
  }
  let fill = 0.6 * sky_fill(j, n, 9.0) + planetshine(j, n, star_direction(j, n, 9.0, 0u));
  return field.color * (direct + fill + 0.004) + field.emission;
}
fn planetshine(j: u32, n: vec3f, sun: vec3f) -> vec3f {
  if (j < 8u) { return vec3f(0.0); }
  let parent = j & 7u;
  let delta = worlds.pos[parent] - worlds.pos[j];
  let direction = normalize(delta);
  let solid_angle = worlds.radius[parent] * worlds.radius[parent] / max(0.01, dot(delta, delta));
  let phase = saturate(0.5 - 0.5 * dot(direction, sun));
  return (worlds.air[parent] + 0.24) * saturate(dot(n, direction)) * (1.74 * phase * solid_angle);
}
// Resolve normals from the same displaced sphere as the patches. The
// cloud deck is under the planet's sky and behind the observer's sky.
@fragment
fn fs_body(in: Globe) -> @location(0) vec4f {
  let j = in.j;
  let n = normalize(in.radial);
  let ray = normalize(in.p);
  let filter_size = length(fwidth(n));
  let giant = worlds.climate[j] == 7u;
  var altitude = 0.0;
  if (!giant) { altitude = surface_height(j, n); }
  var c = vec3f(0.0);
  var weight = 1.0;
  var towers = 1.0;
  var deck = vec4f(1.0);
  if (giant) {
    let field = giant_field(j, n, filter_size);
    deck = deck_tint(field);
    let mu = saturate(dot(n, -ray));
    let rim = pow(1.0 - mu, 4.0) * smoothstep(-0.06, 0.43, dot(n, -normalize(worlds.pos[j])));
    c = giant_belts(j, n, field) * pow(max(0.001, mu), 0.36) + 0.24 * worlds.air[j] * rim;
    weight = 1.0 - smoothstep(0.004, 0.019, filter_size);
    towers = 0.19 + 0.32 * worlds.eddy[j];
  } else {
    let foot = filter_size * worlds.radius[j];
    var normal = n;
    if (foot < 3.2) { normal = orbital_normal(j, n, altitude, foot); }
    c = orbital(j, n, normal, ray, altitude, foot);
  }
  if (j == u32(cam.home)) { return vec4f(aerial_air(c, ray, length(in.p)), 1.0); }
  let body_sun = star_direction(j, n, 0.0, 0u);
  let shell_raw = short_column(j, n, ray, altitude, weight, false, deck).light;
  let shell_mu = abs(dot(n, ray));
  let shell_limb = smoothstep(0.06, 0.24, shell_mu);
  let day_t = smoothstep(-0.20, 0.08, dot(n, body_sun));
  let night_t = 0.035 + 0.965 * smoothstep(-0.34, -0.06, dot(n, body_sun));
  let twi_tint = dot(shell_raw.rgb, vec3f(0.21, 0.72, 0.07)) * vec3f(0.46, 0.62, 0.88);
  let shell_rgb = mix(twi_tint * night_t, shell_raw.rgb, day_t) * shell_limb;
  let shell_a = shell_raw.a * shell_limb;
  c = c * (1.0 - towers * shell_a) + towers * shell_rgb;
  c = distant_air(j, n, ray, max(0.0, altitude), c);
  let home = u32(cam.home);
  let atmo_top = select(32.0, 72.0, worlds.climate[home] == 7u);
  let home_r = worlds.radius[home] + atmo_top;
  let eye = cam.normal * (worlds.radius[home] + cam.height);
  if (cam.height < atmo_top || dot(eye + in.p, ray) >= 0.0 || length(eye + in.p) < home_r) {
    c = scatter(ray, c);
  }
  return vec4f(c, 1.0);
}
struct Ring {
  @builtin(position) clip: vec4f,
  @location(0) q: vec3f,
  @location(1) @interpolate(flat) j: u32,
}
@vertex
fn vs_ring(@builtin(vertex_index) i: u32, @builtin(instance_index) j: u32) -> Ring {
  if (worlds.density[j] <= 0.0) { return Ring(HIDDEN, vec3f(0), j); }
  let uv = (vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0) * worlds.outer[j];
  let q = ring_point(j, vec3f(uv.x, 0.0, uv.y));
  return Ring(body_clip(j, center(j) + q * worlds.radius[j]), q, j);
}
@fragment
fn fs_ring(in: Ring) -> @location(0) vec4f {
  let j = in.j;
  let d = length(in.q);
  let offset = center(j) + in.q * worlds.radius[j];
  let ray = normalize(offset);
  let sun = normalize(-worlds.pos[j]);
  let q = (d - worlds.inner[j]) / max(0.01, worlds.outer[j] - worlds.inner[j]);
  let foot = fwidth(q);
  if (q < -0.04 || q > 1.04) { discard; }
  let local_sun = normalize(-worlds.pos[j] - in.q * worlds.radius[j]);
  // Far-side ice is also seen through the giant's tangent haze.
  let along = dot(in.q, ray);
  let tangent = length(in.q - ray * along);
  let scale = worlds.air_scale_km[j] / worlds.radius[j];
  let chord = smoothstep(0.0, 0.5, along) * smoothstep(0.0, 0.5, dot(center(j), ray) / worlds.radius[j]);
  // The slant column grows as sqrt(2 pi R/H). On the night side
  // the haze has no direct inscattering to offset that extinction.
  let night = 1.0 - smoothstep(-0.22, 0.18, dot(in.q - ray * along, sun));
  let column_depth = sqrt(TAU / max(0.0001, scale)) * chord;
  let altitude = max(0.0, tangent - 1.0) / max(0.0001, scale);
  let transmission = exp(-column_depth * exp(-altitude / mix(1.0, 6.0, night)));
  let dark = umbra(j, in.q, local_sun) * select(1.0, transmission, has_air(j));
  let pole = worlds.pole[j];
  let a = normalize(cross(pole, vec3f(0.0, 1.0, 0.0)));
  let angle = atan2(dot(in.q, cross(a, pole)), dot(in.q, a)) - kepler(d);
  let profile = worlds.ring_profile[j];
  let winding = (2.0 + profile.x) * angle + 43.0 * q * profile.z;
  let az = vec2f(cos(angle), sin(angle));
  let level = max(0.0, log2(max(0.001, foot) * 512.0));
  let clutch = detail(az * 0.61 + 0.27 * q, level);
  let wave = sin(winding + 0.87 * sin(winding * 3.0 + 33.0 * q));
  let wake = (clutch.g - 0.5) * 0.72 + wave * 0.19;
  let line = detail(vec2f(q * 1.08 + 0.009 * wake, 0.49 + 0.041 * wake), level);
  let rib_aa = 1.0 - smoothstep(0.0008, 0.009, foot);
  let f = q * (0.67 + 0.75 * profile.z);
  let ripples = 0.21 * sin(246.0 * f) + 0.16 * sin(562.0 * f) + 0.075 * sin(912.0 * f);
  let ribs = (0.62 + 0.81 * line.g) * (1.0 + (ripples + wake * 0.54) * rib_aa);
  let grazing = 0.71 + 0.39 / (0.27 + abs(dot(ray, worlds.pole[j])));
  let backlit = min(5.0, phase_hg(dot(ray, sun), 0.68));
  let stripe = 0.35 * sin((profile.x * q + profile.z) * TAU) + 0.37 * (line.r - 0.5);
  let frost = smoothstep(0.21, 0.87, q * (0.52 + stripe) + 0.66 * profile.z);
  let tint = mix(worlds.ring_tint[j], worlds.ring_ice[j], frost);
  let emission = dark * (0.42 + 0.27 * backlit + 0.12 * phase_hg(dot(ray, sun), -0.38)) * (0.53 + 0.57 * line.b + 0.47 * line.g + 0.37 * wake);
  let bounce = (0.52 + 0.46 * line.r) * (1.0 - dark) * vec3f(0.018, 0.032, 0.062);
  let color = tint * emission + bounce;
  let distant = (1.0 - smoothstep(0.32, 0.54, abs(q - 0.5))) * worlds.density[j] * 0.42;
  let far = smoothstep(0.016, 0.11, foot);
  let threads = 0.24 * sin(q * 473.0 + 1.4 * sin(q * 119.0)) + 0.14 * sin(q * 852.0);
  let belt = ring_belts(j, saturate(q));
  let band = ring_tau(j, d, 0.63 * foot);
  let filling = saturate((band / max(0.00001, belt) - 0.14) / 0.86);
  let tau = band * ribs * (1.0 + threads * rib_aa);
  let cover = mix(tau, distant, far);
  let eye_height = abs(dot(center(j), pole)) / worlds.radius[j];
  let sheet = smoothstep(0.045, 0.43, length(offset) / worlds.radius[j])
    * smoothstep(0.0001, 0.012, eye_height + 0.48 * abs(dot(ray, pole)));
  let column = max(0.0, cover * grazing);
  // Multiple scattering raises the brightness of dense ice while direct
  // transmission falls to zero. Keep the low-density divisions open.
  // Grain texture modulates reflectance without opening holes in a full belt.
  let inner = smoothstep(0.0, 0.014, q) * (1.0 - smoothstep(0.86, 1.0, q));
  let ice = max(inner * smoothstep(0.0, 0.32, worlds.density[j]), smoothstep(0.0, 0.12, belt * grazing));
  let resolved = ice * mix(0.12, 0.996 + 0.003 * saturate(column), filling);
  let alpha = sheet * mix(resolved, 1.0 - exp(-3.8 * column), far);
  if (alpha < 0.001) { discard; }
  let reflectance = 0.32 + 0.68 * (1.0 - exp(-2.4 * column));
  // A near ring can cross the projected disc in front of *all* its
  // air. Use the direction to the closest point to distinguish the
  // foreground arc from grains behind a tangent atmospheric chord.
  let observer = cam.normal * (worlds.radius[cam.home] + cam.height);
  let top = worlds.radius[cam.home] + select(32.0, 72.0, worlds.climate[cam.home] == 7u);
  var path = vec4f(0, 0, 0, 1);
  if (dot(observer + offset, ray) >= 0.0 || length(observer + offset) < top || cam.height < top - worlds.radius[cam.home]) {
    path = aerial_path(ray, length(offset));
  }
  let radiance = color * (reflectance * alpha);
  return vec4f(radiance * path.a + path.rgb * alpha, alpha);
}
