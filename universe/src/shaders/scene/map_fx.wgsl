const CHART_UNITS = vec3f(1.18, 0.76, 1.18);
fn sector_position() -> vec3f {
  let star = system_state.star;
  let p = -center(24u);
  return vec3f(sector_eye(star, 0u, p.x), sector_eye(star, 1u, p.y), sector_eye(star, 2u, p.z));
}
// Physics-based celestial-sphere Interstellar Medium (ISM): 3-tap fBm with zero
// per-pixel Voronoi cosmic_web evaluations so 3456x2234 space views stay fast & crisp.
// Subtle velvet-obsidian deep space with clean sapphire/teal/warm starlight bands.
fn galactic_dust(ray: vec3f) -> vec3f {
  let eye_off = sector_position();
  let fl = vec3i(floor(eye_off));
  let sx = system_state.sx + fl.x; let sy = system_state.sy + fl.y; let sz = system_state.sz + fl.z;
  let g = vec3i(galaxy_cell(sx), galaxy_cell(sy), galaxy_cell(sz));
  let home = ((g.x & 33554431) | (g.y & 33554431) | (g.z & 33554431)) == 0;
  let gseed = galaxy_seed(g.x, g.y, g.z);
  let sub = eye_off - vec3f(fl);
  let ox_v = vec3f(galaxy_local(sx, g.x), galaxy_local(sy, g.y), galaxy_local(sz, g.z)) + sub;
  let cell_edge = max(abs(ox_v.x), max(abs(ox_v.y), abs(ox_v.z))) * 0.015625;
  let gal_w = 1.0 - smoothstep(0.72, 0.98, cell_edge);
  let pole_raw = normalize(vec3f(galaxy_pole(gseed, home, 0u), galaxy_pole(gseed, home, 1u), galaxy_pole(gseed, home, 2u)));
  let gal_n = normalize(mix(vec3f(0.32, 0.88, -0.35), pole_raw, gal_w));
  let ctr = vec3f(galaxy_center(g.x, g.y, g.z, 0u), galaxy_center(g.x, g.y, g.z, 1u), galaxy_center(g.x, g.y, g.z, 2u));
  let loc = ox_v - ctr;
  let rd = normalize(ray / CHART_UNITS);
  let world_p = vec3f(f32(sx & 127), f32(sy & 127), f32(sz & 127)) + sub;
  let pos_u = fract(world_p * 0.0078125);
  let r_gal = galaxy_radius(g.x, g.y, g.z);
  let rn = length(loc) / max(1.0, r_gal);
  let env_hab = mix(0.38, 0.42 + 0.52 * exp(-rn * 1.15), gal_w);
  // Smooth periodic regional chemistry (zero extra 3D texture reads, 100% rebase-invariant).
  let ang = pos_u * TAU;
  let ch0 = 0.5 + 0.5 * sin(ang.x + 0.7 * cos(ang.y));
  let ch1 = 0.5 + 0.5 * cos(ang.y - 0.6 * sin(ang.z));
  let ch2 = 0.5 + 0.5 * sin(ang.z + 0.8 * cos(ang.x));
  let tilt_n = normalize(gal_n + vec3f(ch0 - 0.5, (ch1 - 0.5) * 0.35, ch2 - 0.5) * 1.05);
  let p0 = rd * 0.68 + pos_u * 2.0;
  let n0 = textureSampleLevel(cells, wrap_smp, p0, 1.5).a;
  let n1 = textureSampleLevel(cells, wrap_smp, (XYZ * rd) * 1.42 + vec3f(n0 * 0.26, -n0 * 0.21, n0 * 0.18) - pos_u * 3.0, 1.0).a;
  let n2 = textureSampleLevel(cells, wrap_smp, (YZX * rd) * 3.10 + vec3f(-n1 * 0.22, n0 * 0.24, -n1 * 0.17) + pos_u * 5.0, 0.5).a;
  let fbm = 0.52 * n0 + 0.32 * n1 + 0.16 * n2;
  // Crisp galactic plane with sparse ethereal wisps (~85% deep obsidian space).
  let lat = abs(dot(rd, tilt_n) + (n0 - 0.5) * 0.24 + (n1 - 0.5) * 0.10);
  let band = exp(-lat * lat * 15.0) * mix(0.40, 1.0, gal_w);
  let cloud = smoothstep(0.46, 0.84, fbm) * (0.14 + 0.86 * band);
  let rift = smoothstep(0.50, 0.78, 0.62 * n1 + 0.38 * n2) * band;
  let trans = exp(-rift * 1.85 * vec3f(0.55, 0.85, 1.25));
  let wisp = exp(-pow((n1 - 0.52 + 0.22 * (n2 - 0.5)) / 0.062, 2.0)) * smoothstep(0.48, 0.80, fbm) * (0.28 + 0.72 * band);
  let c_saph = vec3f(0.05, 0.18, 0.54);
  let c_oiii = vec3f(0.05, 0.38, 0.50);
  let c_gold = vec3f(0.42, 0.26, 0.12);
  let c_rose = vec3f(0.44, 0.12, 0.26);
  let pal_a = mix(mix(c_saph, c_oiii, smoothstep(0.28, 0.72, ch0)), mix(c_gold, c_rose, smoothstep(0.28, 0.72, ch0)), smoothstep(0.38, 0.78, ch1));
  let pal_b = mix(mix(c_oiii, c_saph, smoothstep(0.26, 0.74, ch2)), mix(c_rose, c_gold, smoothstep(0.26, 0.74, ch2)), smoothstep(0.36, 0.74, ch0));
  let starlight = mix(vec3f(0.015, 0.024, 0.046), vec3f(0.032, 0.025, 0.018), smoothstep(0.32, 0.68, ch0)) * band * smoothstep(0.30, 0.76, fbm);
  let veil = mix(pal_a, vec3f(0.04, 0.12, 0.32), 0.35) * (cloud * 0.16 * env_hab);
  let filament = mix(pal_b, pal_a * 1.2, smoothstep(0.35, 0.75, n2)) * (wisp * 0.24 * env_hab);
  let base = vec3f(0.00018, 0.00032, 0.00072) + trans * (starlight + veil) + filament * (0.45 + 0.55 * trans);
  return base * (1.0 - 0.95 * smoothstep(0.55, 0.96, cam.warp));
}
fn map_ray_orig() -> vec3f {
  let d = -11.2 / max(0.18, map_state.zoom);
  let oz = d * cos(map_state.pitch);
  return vec3f(oz * sin(map_state.yaw), d * sin(map_state.pitch), oz * cos(map_state.yaw)) / CHART_UNITS;
}
fn map_ray_dir(qa: vec2f) -> vec3f {
  let cy = cos(map_state.yaw); let sy = sin(map_state.yaw);
  let cp = cos(map_state.pitch); let sp = sin(map_state.pitch);
  let v = normalize(vec3f(qa / 1.65, 1.0));
  let dz = -v.y * sp + v.z * cp;
  return normalize(vec3f(v.x * cy + dz * sy, v.y * cp + v.z * sp, -v.x * sy + dz * cy) / CHART_UNITS);
}
// Continuous 3D camera-registered interstellar gas & dust volume across all map zoom levels.
// Evaluates each ray sample's own world galaxy cell with smooth ±64 cell envelopes so
// clicking or panning across any sector or galaxy_cell boundary never flashes to black.
fn map_sky_backdrop(q: vec2f) -> vec4f {
  let bg = vec3f(0.0004, 0.0007, 0.0016);
  let ro = map_ray_orig();
  let rd = map_ray_dir(q);
  let c0_i = vec3i(map_state.cx, map_state.cy, map_state.cz);
  let world_base = vec3f(f32(map_state.cx & 63), f32(map_state.cy & 63), f32(map_state.cz & 63)) + map_state.offset;
  let b = dot(ro, rd);
  let disc = b * b - (dot(ro, ro) - 1936.0);
  if (disc <= 0.0) { return vec4f(bg, 1.0); }
  let sq = sqrt(disc);
  let t0 = max(0.0, -b - sq);
  let t1 = -b + sq;
  if (t1 <= t0) { return vec4f(bg, 1.0); }
  let ds = (t1 - t0) / 3.0;
  var acc = vec3f(0.0);
  var trans = vec3f(1.0);
  var has_gal = false;
  var cache_sg = vec3i(0);
  var cache_in = false;
  var cache_n = vec3f(0.0, 1.0, 0.0);
  var cache_ctr = vec3f(0.0);
  var cache_r = 42.0;
  for (var k = 0; k < 3; k++) {
    let t = t0 + (f32(k) + 0.5) * ds;
    let rel = ro + rd * t;
    let d_focus = length(rel);
    let edge = 1.0 - smoothstep(24.0, 44.0, d_focus);
    if (edge <= 0.001) { continue; }
    let shift = map_state.offset + rel;
    let fl = floor(shift);
    let sp = c0_i + vec3i(fl);
    let sub = shift - fl;
    let sg = vec3i(galaxy_cell(sp.x), galaxy_cell(sp.y), galaxy_cell(sp.z));
    let ox_v = vec3f(galaxy_local(sp.x, sg.x), galaxy_local(sp.y, sg.y), galaxy_local(sp.z, sg.z)) + sub;
    let cell_env = 1.0 - smoothstep(0.75, 0.99, max(abs(ox_v.x), max(abs(ox_v.y), abs(ox_v.z))) * 0.015625);
    var core_w = 0.0;
    var arm_w = 0.22;
    if (cell_env > 0.0) {
      if (!has_gal || any(sg != cache_sg)) {
        has_gal = true;
        cache_sg = sg;
        cache_in = galaxy_exists(sg.x, sg.y, sg.z);
        if (cache_in) {
          let s_home = ((sg.x & 33554431) | (sg.y & 33554431) | (sg.z & 33554431)) == 0;
          let s_seed = galaxy_seed(sg.x, sg.y, sg.z);
          cache_n = normalize(vec3f(galaxy_pole(s_seed, s_home, 0u), galaxy_pole(s_seed, s_home, 1u), galaxy_pole(s_seed, s_home, 2u)));
          cache_ctr = vec3f(galaxy_center(sg.x, sg.y, sg.z, 0u), galaxy_center(sg.x, sg.y, sg.z, 1u), galaxy_center(sg.x, sg.y, sg.z, 2u));
          cache_r = max(1.0, galaxy_radius(sg.x, sg.y, sg.z));
        }
      }
      if (cache_in) {
        let loc = ox_v - cache_ctr;
        let gal_d = dot(loc, cache_n);
        let rn = length(loc - cache_n * gal_d) / cache_r;
        core_w = exp(-rn * rn * 3.8) * exp(-abs(gal_d) / 10.0) * cell_env;
        arm_w += exp(-rn * 1.35) * exp(-abs(gal_d) / 15.0) * cell_env * 0.85;
      }
    }
    let u0 = fract((world_base + rel) * 0.015625);
    let c0 = textureSampleLevel(cells, wrap_smp, u0, 1.2);
    let curl = vec3f(c0.y - c0.z, c0.z - c0.x, c0.x - c0.y);
    let c1 = textureSampleLevel(cells, wrap_smp, fract(u0 * 3.0) + curl * 0.24, 0.8);
    let ridge = pow(1.0 - abs(c1.a * 2.0 - 1.0), 2.4);
    let cloud = smoothstep(0.24, 0.80, 0.54 * c0.a + 0.46 * c1.a);
    let dust = smoothstep(0.48, 0.86, 0.60 * c0.r + 0.40 * c1.r) * arm_w;
    let fil = ridge * (0.45 + 0.55 * cloud);
    let cool = vec3f(0.07, 0.19, 0.44) * (cloud * 0.68 + fil * 0.55) * arm_w;
    let warm = vec3f(0.44, 0.25, 0.11) * (0.45 + 0.55 * c0.g) * core_w;
    let rose = vec3f(0.48, 0.10, 0.24) * fil * smoothstep(0.44, 0.86, c0.g) * arm_w;
    let step_w = edge * min(ds, 28.0) * 0.012;
    acc += trans * (cool + warm * 0.68 + rose * 0.50) * step_w;
    trans *= exp(-dust * step_w * vec3f(0.50, 0.76, 1.16));
  }
  return vec4f(bg + acc, 1.0);
}
@fragment
fn fs_slip(in: Screen) -> @location(0) vec4f {
  var color = vec3f(0.0);
  if (cam.heat > 0.001) {
    let screen = in.q / vec2f(cam.aspect, 1.0);
    // Heated gas streams past the canopy with the ship, independent of
    // the shape of the viewport. There is no empty central aperture.
    let ray = sight(in.q);
    let heat = cell(ray * 0.63 + cam.time * vec3f(0.012, -0.021, 0.037));
    let wind = cell(ray.yzx * 1.77 + 0.17 * heat.aar - 0.061 * cam.time);
    let strain = pow(abs(screen.x), 4.0) + 0.69 * pow(abs(screen.y), 4.0);
    let ion = smoothstep(0.31, 0.84, 0.62 * heat.a + 0.38 * wind.a);
    let flux = select(0.26, 0.46, cam.home >= 24);
    let glow = flux * cam.heat * (0.032 + 0.16 * ion + strain * (0.043 + 0.23 * ion));
    var gas = vec3f(1.54, 0.348, 0.109);
    if (cam.home >= 24) { gas = 0.73 * stellar_plasma(u32(cam.home)); }
    color = gas * glow;
  }
  return vec4f(color, 0.0);
}
// Stars, Keplerian ring dust, warp ribbons and world-space precipitation
struct Streak {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) color: vec3f,
  @location(2) @interpolate(flat) crown: f32,
}
fn hide() -> Streak {
  return Streak(HIDDEN, vec2f(0.0), vec3f(0.0), 0.0);
}
fn flare(i: u32, clip: vec4f, width: f32, stretch: f32, color: vec3f) -> Streak {
  if (clip.w < NEAR || max(abs(clip.x), abs(clip.y)) > clip.w * 1.45) { return hide(); }
  let uv = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
  let inv_aspect = vec2f(1.0 / cam.aspect, 1.0);
  let xy = clip.xy / inv_aspect;
  let axis = normalize(xy + vec2f(0.000001, 0.0));
  // Resolve the crowded chart arms with a finite point spread. Preserve
  // integrated light when a star covers less than the filter footprint.
  let source = max(1.85 / cam.view_h, width * 0.00221);
  let spread = select(source, max(source, 2.82 / cam.view_h), map_state.open == 1);
  let size = spread * clip.w;
  let head = (axis * uv.x + vec2f(-axis.y, axis.x) * uv.y) * size;
  let offset = xy * (uv.x - 1.0) * 0.5 * stretch;
  let energy = source / spread;
  return Streak(vec4f((xy + head + offset) * inv_aspect, clip.zw), uv, color * (energy * energy), 0.0);
}
@vertex
fn vs_star(@builtin(vertex_index) i: u32, @builtin(instance_index) j: u32) -> Streak {
  if (map_state.open == 1) { return hide(); }
  if (cam.submerged > 0.95 && cam.warp == 0.0) { return hide(); }
  if (j == stars._len) {
    // Keep a sight for locks outside the local pip set, including a
    // distant moon or a handoff into the target's own frame.
    let moon = cam.lock_slot >= 8 && cam.lock_slot < 24;
    let remote = moon && (cam.home >= 24 || (cam.home & 7) != (cam.lock_slot & 7));
    if (cam.photo != 0 || (!remote && cam.lock_slot != 27 && cam.lock_slot != cam.home)) { return hide(); }
    let clip = project(cam.lock_dir);
    let uv = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
    let q = clip.xy + uv * clip.w * 0.035 * vec2f(1.0 / cam.aspect, 1.0);
    return Streak(vec4f(q, clip.zw), uv, vec3f(0.16, 0.78, 0.69), -1.0);
  }
  if (j > stars._len + u32(system_state.planet_count)) {
    let slot = 23u + j - stars._len - u32(system_state.planet_count);
    let p = center(slot);
    let clip = project(p);
    let angle = worlds.radius[slot] / length(p);
    if (clip.w <= NEAR || angle < 0.002 || angle > 0.94) { return hide(); }
    let visible = select(cam.sun_visible, cam.companion_visible, slot == 25u) * (1.0 - smoothstep(0.90, 0.995, cam.warp));
    if (visible <= 0.0) { return hide(); }
    let uv = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
    let size = 2.54 * cam.focal * angle;
    if (spectral_class(slot) == 8u) {
      let xy = clip.xy + uv * max(size, 0.085) * clip.w / vec2f(cam.aspect, 1.0);
      return Streak(vec4f(xy, clip.zw), uv, vec3f(0.85, 1.12, 1.95) * visible * stellar_path(normalize(p)), -7.0);
    }
    let xy = clip.xy + uv * size * clip.w / vec2f(cam.aspect, 1.0);
    let gain = visible * smoothstep(0.002, 0.037, angle) * (1.0 - smoothstep(0.69, 0.94, angle));
    return Streak(vec4f(xy, clip.zw), uv, stellar_tint(slot) * gain * stellar_path(normalize(p)), -5.0);
  }
  if (j > stars._len) {
    // The unresolved image and the mesh use the same physical centre.
    // Put the optical footprint on the near face, behind every occluder.
    let slot = j - stars._len - 1u;
    let p = center(slot);
    let r = worlds.radius[slot];
    let depth = dot(p, cam.forward);
    if (depth <= r || r <= 0.0 || slot == u32(cam.home)) { return hide(); }
    let apparent = 0.5 * cam.view_h * cam.focal * r / depth;
    let radius = clamp(cam.view_h * 0.00185, 2.24, 4.5);
    let weight = 1.0 - smoothstep(0.42, 1.74, apparent / radius);
    if (weight <= 0.0) { return hide(); }
    let clip = project(p * (1.0 - 1.01 * r / depth));
    let uv = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
    let q = clip.xy + uv * (radius * 7.0 * clip.w / cam.view_h) * vec2f(1.0 / cam.aspect, 1.0);
    // Disk-integrated Lambert phase. Ice in a ring reflects a separate,
    // foreshortened component even when the planet itself is a crescent.
    let to_eye = -normalize(p);
    let sun = -normalize(worlds.pos[slot]);
    let mu = clamp(dot(to_eye, sun), -1.0, 1.0);
    let phase = (sqrt(max(0.0, 1.0 - mu * mu)) + mu * acos(-mu)) / 3.14159265;
    let rock = mix(worlds.rock_hi[slot], worlds.water_shallow[slot], 0.54 * worlds.ocean_frac[slot]);
    let deck = lab_rgb(0.5 * (worlds.giant_lo[slot] + worlds.giant_hi[slot]));
    let cloud = mix(select(rock, deck, worlds.climate[slot] == 7u), worlds.haze[slot], 0.33 * worlds.cloud_cover[slot]);
    let reflectance = (0.15 + cloud) / (0.15 + max(cloud.r, max(cloud.g, cloud.b)));
    let glint = reflectance * (0.41 + 1.69 * worlds.albedo[slot]) * phase;
    let tilt = abs(dot(worlds.pole[slot], to_eye) * dot(worlds.pole[slot], sun));
    let ice = worlds.ring_ice[slot] * sqrt(tilt) * select(0.0, 0.42, worlds.density[slot] > 0.0);
    let open = select(smoothstep(0.0, 62.0, cam.height), 1.0, cam.home >= 24 || worlds.climate[cam.home] == 5u);
    // Keep the entire orbit lit. Fade only on leaving the system, up
    // to the distance where acquire_sight resolves just one star.
    let gain = open * weight * (1.0 - smoothstep(0.90, 0.995, cam.warp)) * (1.0 - smoothstep(1.1e6, 1.0e8, length(p)));
    let color = (glint + ice) * sqrt(daylight(slot)) * (5.4 * gain);
    return Streak(vec4f(q, clip.zw), uv, color, -4.0);
  }
  let eye = sector_position();
  let source = vec3f(stars.x[j], stars.y[j], stars.z[j]);
  let offset = source - eye;
  let dist = length(offset);
  if (dist >= 10.5) { return hide(); }
  let home = all(abs(source) < vec3f(0.5));
  let fr_mag = fract(stars.mag[j]);
  let in_arm = fr_mag >= 0.5;
  let emission = select(fr_mag, fr_mag - 0.5, in_arm) * 2.083333;
  let sky_w = mix(select(0.06, 1.0, in_arm), 1.0, 1.0 - smoothstep(0.6, 1.8, dist));
  // A neutron star is still subpixel long after a giant would fill
  // the point spread function. Resolve by angular size in the lens.
  let diameter = worlds.radius[24] * cam.focal / max(1.0, length(center(24u)));
  let resolve = sky_w * select(1.0, 1.0 - smoothstep(0.0017, 0.0056, diameter), home);
  if (resolve == 0.0) { return hide(); }
  let d = normalize(select(offset * CHART_UNITS, center(24u), home));
  let above = dot(d, cam.normal);
  let atmospheric = has_air(u32(cam.home));
  let night_sky = 1.0 - smoothstep(-0.12, 0.14, dot(cam.normal, cam.sun));
  let open = select(1.0, smoothstep(0.03, 0.44, above) * mix(0.018, 0.92, night_sky) * sky_path(d).a + 0.98 * smoothstep(16.0, 54.0, cam.height) * sky_path(d).a, atmospheric);
  let spectral = u32(stars.mag[j]);
  let tint = pow(vec3f(star_r(spectral), star_g(spectral), star_b(spectral)), vec3f(1.48));
  let ly = offset * CHART_UNITS;
  // Approximate visible-band response relative to the solar spectrum.
  let visual = array<f32, 10>(0.46, 0.89, 1.0, 1.04, 0.87, 0.36, 0.062, 0.63, 0.55, 0.00004);
  let flux = visual[spectral] * star_luminosity(spectral) / max(0.000001, dot(ly, ly));
  let mag = log2(1.0 + 8.0 * sqrt(flux));
  let fade = (1.0 - smoothstep(8.8, 10.5, dist)) * resolve;
  let compact = spectral >= 8u;
  let warp_blur = 1.0 - smoothstep(0.55, 0.94, cam.warp);
  let hot = mix(open * (1.0 - cam.submerged), 1.0, smoothstep(0.22, 0.86, cam.warp) * cam.supercruise) * warp_blur * fade * (0.18 + mag * 0.54 + select(0.0, 1.8 / (0.5 + dist), compact));
  let clip = project(d * 2.0e14);
  let drive = max(cam.warp, 0.72 * cam.supercruise);
  let heading = saturate(dot(d, cam.forward));
  let sine = sqrt(max(0.0, 1.0 - heading * heading));
  let doppler = mix(vec3f(0.42, 0.79, 1.61), vec3f(1.69, 0.79, 0.29), smoothstep(0.43, 0.8, sine));
  let shifted = mix(tint, doppler, 0.82 * smoothstep(0.0, 0.44, drive));
  let motion = drive * sine;
  // Projected XY scales as tan(theta). Multiplying by cos(theta)
  // gives a finite sin(theta) trail and a still central star.
  let stretch = 0.66 * drive * heading;
  let energy = shifted * hot / (1.0 + 2.4 * motion);
  // Use the catalogue's intrinsic optical emission, attenuated in light-years.
  // A single luminance threshold applies to every spectrum.
  let luminance = dot(tint, vec3f(0.2126, 0.7152, 0.0722)) * emission;
  let crown = smoothstep(0.021, 0.045, luminance / max(0.000001, dot(ly, ly)));
  if (clip.w <= NEAR) { return hide(); }
  let uv = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
  let wing = crown / (1.0 + 12.0 * motion);
  let size = (2.5 + 11.0 * wing) * max(0.00221, 2.0 / cam.view_h);
  let angle = atan2(clip.y, clip.x * cam.aspect + 1e-6) * smoothstep(0.0, 0.008, motion);
  let head = mat2x2f(cos(angle), sin(angle), -sin(angle), cos(angle)) * uv * size * clip.w / vec2f(cam.aspect, 1.0);
  let trail = clip.xy * (uv.x - 1.0) * 0.5 * stretch;
  return Streak(vec4f(clip.xy + head + trail, clip.zw), uv, energy, 1.0 + wing);
}
@vertex
fn vs_particle(@builtin(vertex_index) i: u32, @builtin(instance_index) j: u32) -> Streak {
  var gain = pool.gain[j];
  if (gain < 0.001) { return hide(); }
  let p = vec3f(pool.x[j], pool.y[j], pool.z[j]);
  let mode = pool.mode[j];
  let dye = pool.tint[j];
  let home = u32(cam.home);
  if (mode == 1u) {
    let q = ring_point(home, p);
    let rel = center(home) + q * worlds.radius[home];
    let clip = project(rel);
    let near = 1.0 - smoothstep(0.025, 0.41, length(rel) / worlds.radius[home]);
    gain *= (1.0 - cam.orbit_lod) * density(home, length(q)) * umbra(home, q, cam.sun) * (0.27 + 0.73 * near);
    let ice = mix(worlds.ring_tint[home], worlds.ring_ice[home], dye * near);
    return flare(i, clip, pool.width[j] * (1.0 + 1.72 * near), 0.0, ice * (0.46 + 0.73 * dye + 1.28 * near) * gain);
  }
  if (mode == 2u) {
    // Drift already gated and phased this ribbon for the current passage.
    let drive = max(cam.warp, 0.72 * cam.supercruise);
    let plasma = max(smoothstep(0.12, 0.3, cam.warp), smoothstep(0.28, 0.6, cam.supercruise));
    let warm = smoothstep(0.84, 0.96, dye);
    let blue = mix(vec3f(0.42, 0.64, 1.15), vec3f(0.84, 0.94, 1.32), saturate(dye * 1.25));
    let c = mix(blue, vec3f(1.38, 0.96, 0.58), warm);
    let xy = p.xy * cam.focal;
    let front = xy / p.z;
    if (any(abs(front) > 1.57 * vec2f(cam.aspect, 1.0))) { return hide(); }
    let radial = smoothstep(0.08, 0.28, length(front));
    let warp_boost = max(cam.fold, cam.warp);
    let exposure = pool.tail[j] * (0.37 + 0.97 * warp_boost + 1.4 * cam.supercruise);
    let past = p.z + exposure * sqrt(max(0.0, p.z - 0.18)) * 2.51;
    let back = xy / past;
    let travel = front - back;
    let speed = max(0.00001, length(travel));
    let normal = vec2f(-travel.y, travel.x) / speed;
    let near = 1.0 - smoothstep(0.64, 3.9, p.z);
    let width = max(2.15 / cam.view_h, pool.width[j] * (0.00215 + 0.00095 * near)) * mix(0.73, 1.0, plasma);
    let uv = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
    let q = mix(back, front, uv.x * 0.5 + 0.5) + width * (normal * uv.y + uv.x * travel / speed);
    let clip = vec4f(q / vec2f(cam.aspect, 1.0), 0.00001, 1.0);
    let energy = gain * radial * (0.24 + 0.48 * near + 0.28 * warp_boost) * (1.0 + 3.4 * cam.supercruise * smoothstep(0.16, 0.91, warp_boost));
    let ignition = select(0.072, 0.01, cam.warp > 0.01);
    let light = smoothstep(ignition, 0.3, drive) * mix(0.58, 1.0, plasma);
    return Streak(clip, uv, c * energy * light, 0.0);
  }
  let wx = worlds.weather_kind[home];
  if ((mode == 0u && wx == 0u) || (mode == 4u && cam.water_depth <= 0.0)) { return hide(); }
  let off = p - cam.normal * (worlds.radius[home] + cam.height) - cam.remainder * (worlds.radius[home] + cam.height);
  let clip = project(off);
  if (clip.w < NEAR || max(abs(clip.x), abs(clip.y)) > clip.w * 1.15) { return hide(); }
  let rain = mode == 0u && (wx == 1u || wx == 6u);
  let drop = vec3f(pool.vx[j], pool.vy[j], pool.vz[j]);
  // Rain follows its physical fall vector. Do not shear the particles
  // sideways across the frame when the pilot strafes.
  let back = project(off - drop * pool.tail[j]);
  let aspect = vec2f(cam.aspect, 1.0);
  let motion = (clip.xy / clip.w - back.xy / max(NEAR, back.w)) * aspect;
  let span = length(motion);
  let axis = select(vec2f(1.0, 0.0), motion / max(0.000001, span), span > 0.000001);
  let uv = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
  let projected = 0.001 * pool.width[j] * cam.focal / clip.w;
  let radius = select(clamp(projected, 1.9 / cam.view_h, select(0.006, 0.046, mode == 5u)),
    max(1.65 / cam.view_h, min(projected, 0.003)), rain);
  let shift = axis * (uv.x * radius + 0.5 * (uv.x - 1.0) * min(select(0.036, 0.054, rain), span))
    + vec2f(-axis.y, axis.x) * uv.y * radius;
  let xy = clip.xy + shift * clip.w / aspect;
  var color = mix(vec3f(0.68, 0.78, 0.88), worlds.air[home] * 0.55 + vec3f(0.45), 0.45);
  if (mode == 4u) {
    let silt = mix(worlds.water_shallow[home], worlds.rock_hi[home], 0.45) * 0.8;
    color = select(silt, mix(color, worlds.biolum[home], dye), worlds.has_reef[home] != 0u);
  }
  else if (mode == 5u) { color = mix(vec3f(1.0), mix(vec3f(0.5), worlds.water_shallow[home] * 1.4, 0.55), cam.submerged); }
  else if (wx == 2u) { color = mix(vec3f(0.84, 0.90, 0.96), worlds.air[home] * 0.35 + vec3f(0.72), 0.45); }
  else if (wx == 3u) { color = mix(worlds.rock_hi[home], worlds.accent[home], 0.52); }
  else if (wx == 4u) { color = select(worlds.rock_lo[home] * 1.6 + vec3f(0.08), vec3f(2.6, 0.43, 0.045), dye > 0.76); }
  else if (wx == 5u) {
    color = mix(worlds.flora_tint[home] * 1.4, worlds.biolum[home] * 1.7, dye);
    // Resolve drifting spores beyond the first few precipitation cells.
    // Near the lens they blur into the surrounding volume.
    let blur = projected / 0.00316;
    gain *= smoothstep(0.030, 0.050, clip.w) / ((1.0 + blur * blur) * (1.0 + 0.34 * span / radius));
  }
  else if (wx == 6u) { color = mix(worlds.water_shallow[home], worlds.haze[home], 0.35) * 1.25; }
  else if (wx == 7u) { color = mix(worlds.haze[home], worlds.accent[home], 0.45) * 1.1; }
  if (rain) {
    // Conserve the drop's energy over the projected trace and over
    // the width of the antialiasing filter on low-density displays.
    // Include the reconstruction footprint in the circle of confusion.
    let blur = projected / 0.0026;
    let focus = 1.0 / (1.0 + blur * blur);
    // A narrow streak covers a linear fraction of a pixel. Using its
    // square root overexposes unresolved rain as the viewport shrinks.
    let trace_length = min(0.054, span);
    let length_coverage = min(1.0, (2.0 * projected + trace_length) / (2.0 * radius + trace_length));
    let exposure = min(0.86, projected / (radius + 0.042 * trace_length)) * focus * length_coverage;
    let light = mix(0.31, 1.0, smoothstep(-0.12, 0.51, dot(cam.normal, cam.sun)));
    // Backlit drizzle catches direct light between the dark curtains.
    // Dense showers self-attenuate, keeping their highlights distinct.
    let scatter = 1.0 - exp(-gain);
    let backlit = 1.0 + 1.6 * pow(saturate(dot(normalize(off), cam.sun)), 6.0);
    let glint = scatter / (0.35 + 1.16 * scatter) * light * backlit * (3.55 + 2.45 * dye);
    return Streak(vec4f(xy, clip.zw), uv, color * glint * exposure, -3.0);
  }
  // A subpixel mote occupies only part of the minimum filtered quad.
  // Preserve its projected area along both axes, including the tail.
  if (mode == 0u && projected < radius) {
    let tail = min(0.036, span);
    gain *= (projected / radius) * ((2.0 * projected + tail) / (2.0 * radius + tail));
  }
  let bubble = select(0.0, -2.0, mode == 5u);
  return Streak(vec4f(xy, clip.zw), uv, color * gain / (1.0 + 12.0 * span), bubble);
}
@fragment
fn fs_flare(in: Streak) -> @location(0) vec4f {
  if (in.crown < -6.5) {
    let d = length(in.uv);
    let axis = min(abs(in.uv.x), abs(in.uv.y));
    let glow = 19.0 / (1.0 + 5700.0 * d * d) + 0.37 * exp(-7.0 * d);
    return vec4f(in.color * (glow + 3.7 * exp(-207.0 * axis - 4.2 * d)) * (1.0 - smoothstep(0.71, 1.0, d)), 0.0);
  }
  if (in.crown < -4.5) {
    let d = length(in.uv);
    let axis = min(abs(in.uv.x), abs(in.uv.y));
    let spikes = 0.095 * exp(-235.0 * axis - 2.1 * d);
    let halo = 0.14 * exp(-7.2 * d) + 0.06 * exp(-2.8 * d);
    return vec4f(in.color * (spikes + halo) * (1.0 - smoothstep(0.62, 1.0, d)), 0.0);
  }
  if (in.crown < -3.5) {
    let d = dot(in.uv, in.uv);
    let light = exp(-19.0 * d) + 0.138 * exp(-4.4 * d);
    return vec4f(in.color * light * (1.0 - smoothstep(0.62, 1.0, d)), 0.0);
  }
  if (in.crown < -2.5) {
    let v = in.uv;
    let needle = exp(-4.6 * v.y * v.y) * (1.0 - smoothstep(0.54, 1.0, abs(v.x)));
    return vec4f(in.color * (0.72 + 0.49 * v.x) * needle, 0.0);
  }
  if (in.crown < -1.5) {
    let r = length(in.uv);
    let glint = in.uv - vec2f(-0.32, 0.34);
    let shine = 0.086 + exp(-21.0 * dot(glint, glint));
    return vec4f(in.color * shine * (1.0 - smoothstep(0.31, 1.0, r)), 0.0);
  }
  if (in.crown < 0.0) {
    let tick = smoothstep(0.37, 0.51, max(abs(in.uv.x), abs(in.uv.y)));
    let ring = 1.0 - smoothstep(0.018, 0.072, abs(length(in.uv) - 0.63));
    let gap = smoothstep(0.12, 0.31, min(abs(in.uv.x), abs(in.uv.y)));
    return vec4f(in.color * ring * gap * tick, 0.0);
  }
  let spot = max(0.0, 1.0 - dot(in.uv, in.uv));
  if (in.crown > 0.0) {
    let crown = in.crown - 1.0;
    let p = in.uv * (2.5 + 11.0 * crown);
    let d = length(p);
    let core = exp(-d * d / (0.57 + 0.38 * crown)) + 0.012 * exp(-9.0 * (d - 1.79) * (d - 1.79));
    let axis = min(abs(p.x), abs(p.y));
    let brightness = dot(in.color, vec3f(0.2126, 0.7152, 0.0722));
    let halo = crown * (0.32 * exp(-3.8 * axis - 0.22 * d) / (0.34 + brightness) + 0.028 / (1.0 + d * d * 0.32));
    return vec4f(in.color * (core + halo) * (1.0 - smoothstep(0.64, 1.0, length(in.uv))), 0.0);
  }
  return vec4f(in.color * spot * spot, 0.0);
}
// Depth-projected chart. Local positions retain their jitter across sectors.
fn map_project(world_p: vec3f) -> vec4f {
  let cy = cos(map_state.yaw);
  let sy = sin(map_state.yaw);
  let cp = cos(map_state.pitch);
  let sp = sin(map_state.pitch);
  let rx = world_p.x * cy - world_p.z * sy;
  let rz = world_p.x * sy + world_p.z * cy;
  let ry = world_p.y * cp - rz * sp;
  let fz = world_p.y * sp + rz * cp + 11.2 / max(0.18, map_state.zoom);
  let focal = 1.65;
  return vec4f(rx * focal / cam.aspect, ry * focal, NEAR, fz);
}
struct MapDot {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) color: vec3f,
  @location(2) @interpolate(flat) color2: vec3f,
  @location(3) @interpolate(flat) style: vec4f,
  @location(4) @interpolate(flat) flags: u32,
  @location(5) @interpolate(flat) opacity: f32,
}
fn chart_point(j: u32) -> vec3f {
  let sector = vec3i(chart_nodes.sx[j], chart_nodes.sy[j], chart_nodes.sz[j]);
  let delta = sector - vec3i(map_state.cx, map_state.cy, map_state.cz);
  let offset = vec3f(chart_nodes.sub_x[j], chart_nodes.sub_y[j], chart_nodes.sub_z[j]);
  return (vec3f(delta) + (offset - map_state.offset)) * CHART_UNITS;
}
@vertex
fn vs_map_star(@builtin(vertex_index) i: u32, @builtin(instance_index) j: u32) -> MapDot {
  let hidden = MapDot(HIDDEN, vec2f(0.0), vec3f(0.0), vec3f(0.0), vec4f(0.0), 0u, 0.0);
  var p = vec3f(0.0);
  var seed = 0u;
  var central = false;
  var fl = 0u;
  var node_alpha = 0.0;
  var markers = 0u;
  var star_w = 1.0;
  if (j < chart_nodes._len) {
    node_alpha = chart_nodes.alpha[j];
    if (node_alpha <= 0.0) { return hidden; }
    p = chart_point(j);
    seed = chart_nodes.star[j];
    fl = chart_nodes.flags[j];
    central = (chart_nodes.sx[j] | chart_nodes.sy[j] | chart_nodes.sz[j]) == 0;
    let selected = i32(j) == map_state.selected_idx;
    let hover = i32(j) == map_state.hover_idx;
    markers = (fl & 8u) | select(0u, 128u, selected) | select(0u, 256u, hover);
    if ((fl & 32u) == 0u && markers == 0u) { return hidden; }
    star_w = select(1.0, max(0.6, cosmos_star_weight(chart_nodes.sx[j], chart_nodes.sy[j], chart_nodes.sz[j], seed)), (fl & 32u) != 0u);
  } else if (j < chart_nodes._len + 93639u) {
    let idx = j - chart_nodes._len;
    let dx = i32(idx % 49u) - 24;
    let dy = i32((idx / 49u) % 39u) - 19;
    let dz = i32(idx / 1911u) - 24;
    let rel = vec3f(f32(dx), f32(dy), f32(dz)) - map_state.offset;
    let d2_in = rel.x * rel.x + rel.y * rel.y * 2.4 + rel.z * rel.z;
    let d2_out = rel.x * rel.x + rel.y * rel.y * 1.58 + rel.z * rel.z;
    if (d2_in <= 21.0 || d2_out >= 576.0) { return hidden; }
    let approx = map_project(rel * CHART_UNITS);
    let pad = 2.0 / max(0.25, approx.w);
    if (approx.w < 0.25 || abs(approx.x) > approx.w * (1.06 + pad) || abs(approx.y) > approx.w * (1.06 + pad)) { return hidden; }
    let sx = map_state.cx + dx;
    let sy = map_state.cy + dy;
    let sz = map_state.cz + dz;
    seed = star_seed(sx, sy, sz);
    star_w = cosmos_star_weight(sx, sy, sz, seed);
    if (star_w <= 0.0) { return hidden; }
    node_alpha = smoothstep(21.0, 86.49, d2_in) * (1.0 - smoothstep(360.0, 576.0, d2_out));
    if (node_alpha <= 0.0) { return hidden; }
    central = (sx | sy | sz) == 0;
    let sub = vec3f(star_offset(seed, 0u), star_offset(seed, 1u), star_offset(seed, 2u));
    p = (rel + sub) * CHART_UNITS;
    let is_bin = central || (rand_key(seed, 88u) > 0.6 && rand_key(seed, 95u) > 0.5);
    fl = select(0u, 16u, is_bin);
  } else {
    let idx2 = j - chart_nodes._len - 93639u;
    let ix = i32(idx2 % 41u) - 20;
    let iy = i32((idx2 / 41u) % 31u) - 15;
    let iz = i32(idx2 / 1271u) - 20;
    let sx = (map_state.cx - (map_state.cx & 1)) + ix * 2;
    let sy = (map_state.cy - (map_state.cy & 1)) + iy * 2;
    let sz = (map_state.cz - (map_state.cz & 1)) + iz * 2;
    let rel = vec3f(f32(sx - map_state.cx), f32(sy - map_state.cy), f32(sz - map_state.cz)) - map_state.offset;
    let d2_out = rel.x * rel.x + rel.y * rel.y * 1.58 + rel.z * rel.z;
    if (d2_out <= 360.0 || d2_out >= 1444.0) { return hidden; }
    let approx = map_project(rel * CHART_UNITS);
    let pad = 2.0 / max(0.25, approx.w);
    if (approx.w < 0.25 || abs(approx.x) > approx.w * (1.06 + pad) || abs(approx.y) > approx.w * (1.06 + pad)) { return hidden; }
    seed = star_seed(sx, sy, sz);
    star_w = cosmos_star_weight(sx, sy, sz, seed);
    if (star_w <= 0.0) { return hidden; }
    node_alpha = smoothstep(360.0, 576.0, d2_out) * (1.0 - smoothstep(961.0, 1444.0, d2_out));
    if (node_alpha <= 0.0) { return hidden; }
    central = (sx | sy | sz) == 0;
    let sub = vec3f(star_offset(seed, 0u), star_offset(seed, 1u), star_offset(seed, 2u));
    p = (rel + sub) * CHART_UNITS;
    let is_bin = central || (rand_key(seed, 88u) > 0.6 && rand_key(seed, 95u) > 0.5);
    fl = select(0u, 16u, is_bin);
  }
  let clip = map_project(p);
  if (clip.w < 0.25) { return hidden; }
  let uv = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
  let lens = select(0, map_state.lens, cam.photo == 0);
  let cls = star_class(seed);
  let cls2 = select(star_class(_hull_hash_u32(seed ^ 99173u)), 5u, central);
  let flags = (fl & 16u) | select(0u, 64u, cls == 9u) | select(0u, markers, cam.photo == 0)
    | select(0u, fl & 1u, lens == 1);
  let score = (f32(fl >> 16u) - 1.0) / 254.0;
  let affinity = select(0.0, smoothstep(0.68, 0.96, score), lens == 2);
  let size = sqrt(star_radius_km(cls) / 8000.0);
  let lum = log2(1.0 + star_luminosity(cls));
  let depth = clamp(12.0 / clip.w, 0.36, 2.1);
  let width = 0.36 + 0.56 * size * sqrt(depth);
  let power = select(0.55 + 0.38 * lum + 1.15 * size, 3.6, cls == 9u) * (0.7 + 0.45 * star_w);
  let spectral = vec3f(star_r(cls), star_g(cls), star_b(cls));
  let companion = vec3f(star_r(cls2), star_g(cls2), star_b(cls2));
  let outer = smoothstep(6.0, 38.0, length(p / CHART_UNITS));
  let energy = depth * (1.32 - 0.64 * outer);
  let gain = energy * (1.0 + 1.8 * affinity);
  let base_r = select(select(6.5, 9.5, (fl & 16u) != 0u || cls == 9u), 10.0, j < chart_nodes._len);
  let radius = select(base_r, 19.0, cam.photo == 0 && markers != 0u);
  let pixel = uv * radius;
  let q = clip.xy + pixel * (2.0 * clip.w / cam.view_h) / vec2f(cam.aspect, 1.0);
  let style = vec4f(width, smoothstep(6.2, 13.5, lum) * min(1.0, depth), TAU * rand_key(seed, 11u), depth);
  let opacity = node_alpha * smoothstep(0.25, 1.2, clip.w);
  return MapDot(vec4f(q, clip.zw), pixel, spectral * power * gain, companion * gain, style, flags, opacity);
}
@fragment
fn fs_map_star(in: MapDot) -> @location(0) vec4f {
  let p = in.uv;
  let r = length(p);
  let axis = min(abs(p.x), abs(p.y));
  let side = max(abs(p.x), abs(p.y));
  let core = exp(-dot(p, p) / (in.style.x * in.style.x));
  let spike = in.style.y * exp(-3.8 * axis - 0.34 * r);
  var c = in.color * (core + 0.042 * exp(-0.72 * r) + 0.09 * spike);
  if ((in.flags & 16u) != 0u) {
    let a = cam.time * 0.52 + in.style.z;
    let v = p - vec2f(cos(a), sin(a)) * (3.8 + in.style.w);
    c += in.color2 * 1.82 * exp(-1.86 * dot(v, v));
  }
  if ((in.flags & 64u) != 0u) {
    let across = dot(p, vec2f(cos(in.style.z), sin(in.style.z)));
    c += in.color * 0.28 * smoothstep(0.95, 1.55, in.style.w) * exp(-2.8 * abs(across) - 0.24 * r);
  }
  c *= 1.0 - smoothstep(7.0, 10.0, r);
  if ((in.flags & 1u) != 0u) {
    let cradle = exp(-0.046 * r * r) * smoothstep(0.8, 3.1, r) * (1.0 - smoothstep(7.0, 10.0, r));
    c += vec3f(0.004, 0.105, 0.047) * cradle * min(1.0, in.style.w) * smoothstep(0.05, 1.2, length(in.color));
  }
  if ((in.flags & 8u) != 0u) {
    let dia = 1.0 - smoothstep(0.12, 1.55, abs(side + axis - 12.0));
    c += vec3f(2.1, 1.38, 0.46) * dia;
  }
  if ((in.flags & 128u) != 0u) {
    let bracket = (1.0 - smoothstep(0.1, 1.2, abs(side - 15.0))) * smoothstep(8.2, 10.0, axis);
    let tick = (1.0 - smoothstep(0.0, 1.0, axis)) * (1.0 - smoothstep(0.7, 1.9, abs(side - 9.0)));
    c += vec3f(1.05, 1.55, 1.95) * (bracket + tick * (0.64 + 0.27 * sin(cam.time * 3.3)));
  }
  if ((in.flags & 256u) != 0u) {
    c += vec3f(0.44) * (1.0 - smoothstep(0.05, 0.99, abs(r - 10.0)));
  }
  return vec4f(c * in.opacity, 0.0);
}
struct MapLine {
  @builtin(position) clip: vec4f,
  @location(0) @interpolate(linear) uv: vec2f,
  @location(1) @interpolate(flat) color: vec3f,
  @location(2) @interpolate(flat) arc: vec2f,
}
// Draw just the active route and nearby systems around the selection.
// Each instance tests one neighbour, without an all-pairs search.
@vertex
fn vs_map_link(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> MapLine {
  let hidden = MapLine(HIDDEN, vec2f(0.0), vec3f(0.0), vec2f(0.0));
  let count = chart_nodes._len;
  let sel = u32(map_state.selected_idx);
  let route = inst == count;
  let node = select(inst, u32(map_state.current_idx), route);
  let nb = sel;
  if (node >= count || sel >= count || node == sel) { return hidden; }
  if (!route && (i32(node) == map_state.current_idx || distance(chart_point(node), chart_point(nb)) > 1.16)) {
    return hidden;
  }
  let pa = chart_point(node);
  let pb = chart_point(nb);
  let a = map_project(pa);
  let b = map_project(pb);
  if (min(a.w, b.w) < 0.25) { return hidden; }
  let clip = select(a, b, vid >= 2u);
  let fade = 1.0 - smoothstep(0.82, 1.16, distance(pa, pb));
  let aspect = vec2f(cam.aspect, 1.0);
  let d = (b.xy / b.w - a.xy / a.w) * aspect;
  let across = vec2f(-d.y, d.x) / max(0.00001, length(d));
  let pixels = 0.5 * cam.view_h * length(d);
  let bend = select(0.0, min(40.0, pixels * 0.09), route);
  let uv = vec2f(mix(-1.5, bend + 1.5, f32(vid & 1u)), f32(vid >> 1u));
  let xy = clip.xy + (across / aspect) * uv.x * (2.0 * clip.w / cam.view_h);
  let alpha = min(chart_nodes.alpha[node], chart_nodes.alpha[nb]) * smoothstep(0.25, 1.2, min(a.w, b.w));
  let c = select(vec3f(0.11, 0.16, 0.22) * fade, vec3f(0.74, 1.03, 1.18), route) * alpha;
  return MapLine(vec4f(xy, clip.zw), uv, c, vec2f(bend, pixels));
}
@fragment
fn fs_map_link(in: MapLine) -> @location(0) vec4f {
  let t = in.uv.y;
  let d = abs(in.uv.x - 4.0 * in.arc.x * t * (1.0 - t));
  let ends = smoothstep(9.0, 21.0, min(t, 1.0 - t) * in.arc.y);
  let dots = abs(fract(t * in.arc.y / 7.0 - cam.time * 0.61) - 0.5);
  let pulse = select(1.0, 1.0 - smoothstep(0.09, 0.26, dots), in.arc.x > 0.0);
  return vec4f(in.color * ends * pulse * (1.0 - smoothstep(0.03, 1.12, d)), 0.0);
}
