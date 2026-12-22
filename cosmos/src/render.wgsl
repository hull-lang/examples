// @hull-structs "./cosmos.hull"

@group(0) @binding(0) var<storage, read> cam: DirectorSlab;
@group(0) @binding(1) var<storage, read> bodies: BodiesSlab;
@group(0) @binding(2) var<storage, read> parts: ParticlesSlab;
@group(0) @binding(3) var planet_tex: texture_2d<f32>;
@group(0) @binding(4) var planet_smp: sampler;

const TAU = 6.2831853;
const MINT = vec3f(0.133, 0.939, 0.694);
const CYAN = vec3f(0.227, 0.730, 1.0);
const BLUE = vec3f(0.188, 0.323, 1.0);
const SPHERE_U = 72u;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn project(p: vec3f) -> vec4f {
  let q = p - cam.eye;
  let w = dot(q, cam.forward);
  let x = dot(q, cam.right) * cam.focal / cam.aspect;
  let y = dot(q, cam.up) * cam.focal;
  return vec4f(x + cam.pan_x * w, y + cam.pan_y * w, 1.0001 * (w - 0.03), w);
}

fn lattice_hash(p: vec3<i32>) -> f32 {
  var h = bitcast<u32>(p.x) * 1664525u + bitcast<u32>(p.y) * 22695477u + bitcast<u32>(p.z) * 2654435769u;
  h = (h ^ (h >> 15u)) * 2246822519u;
  h = (h ^ (h >> 13u)) * 3266489917u;
  return f32((h ^ (h >> 16u)) >> 8u) / 16777216.0;
}

fn noise(p: vec3f) -> f32 {
  let c = vec3<i32>(floor(p));
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let o = vec2<i32>(0, 1);
  let a = mix(lattice_hash(c), lattice_hash(c + o.yxx), u.x);
  let b = mix(lattice_hash(c + o.xyx), lattice_hash(c + o.yyx), u.x);
  let d = mix(lattice_hash(c + o.xxy), lattice_hash(c + o.yxy), u.x);
  let e = mix(lattice_hash(c + o.xyy), lattice_hash(c + o.yyy), u.x);
  return mix(mix(a, b, u.y), mix(d, e, u.y), u.z);
}

// `foot` is the pixel footprint in input units. Octaves above Nyquist fade out.
fn fbm(p0: vec3f, octaves: i32, foot: f32) -> f32 {
  var p = p0;
  var amp = 0.5;
  var sum = 0.0;
  var total = 0.0;
  var width = foot;
  for (var i = 0; i < octaves; i++) {
    let keep = amp * (1.0 - smoothstep(0.35, 0.9, width));
    sum += keep * noise(p);
    total += keep;
    p = vec3f(p.z * 0.8 + p.x * 0.6, p.y, p.z * 0.6 - p.x * 0.8) * 2.03 + 17.3;
    amp *= 0.52;
    width *= 2.03;
  }
  return sum / max(total, 0.0001);
}

// ---------------------------------------------------------------------------
// Planet bake: one equirect map (land, cloud, city, dryness), rendered once
// ---------------------------------------------------------------------------

const LAND = array<u32, 256>(
  0, 0, 0, 0, 0, 0, 0, 0, 0, 16712184,
  0, 0, 3221225472, 67108863, 224, 6, 1612709888, 33554319, 32, 48,
  3494903808, 33552391, 3222274048, 393471, 2012217344, 16773183, 4278714368, 4112383, 4294967294, 4294967295,
  84131871, 0, 4294967292, 4294967295, 61471, 0, 4294967264, 115140, 4294967160, 4294967295,
  2147483616, 98416, 4294967100, 511705087, 2147418496, 1073742832, 4294967088, 50593791, 4294836224, 3758100471,
  4294967256, 25296895, 4294705152, 3221229567, 4294967295, 524287, 4294443008, 2147490303, 4294967295, 524287,
  4293918720, 2147484671, 4294705151, 131071, 4293918720, 3758096511, 4294820831, 327679, 4293918720, 3758096447,
  4294705057, 16383, 4293918720, 3758096415, 4294704768, 141311, 4292870144, 3221225503, 4294959119, 239615,
  4290772992, 3758096399, 4294963615, 18431, 4286578688, 4026531844, 4294967295, 2047, 1056964608, 4160749576,
  4294701055, 2047, 469762048, 4227858432, 4280287231, 1023, 1006632960, 4227858449, 2116018175, 254,
  4160749568, 4227858497, 1007665151, 62, 2147483648, 4227858435, 470007807, 124, 0, 4227858434,
  402718719, 2168, 0, 4160750564, 134479871, 32, 0, 4026533872, 268697599, 4104,
  0, 16368, 131068, 788, 0, 16368, 65528, 920, 0, 65528,
  32760, 34704, 0, 524280, 16368, 986160, 0, 1048568, 16368, 1966272,
  0, 524272, 16352, 1048576, 0, 524256, 32736, 311296, 0, 262112,
  229360, 913408, 0, 262016, 204784, 1046528, 0, 262016, 106464, 2096640,
  0, 65408, 106464, 4194048, 0, 32640, 4064, 8388352, 0, 16320,
  1984, 8388096, 0, 16320, 960, 4169216, 0, 4032, 0, 4063744,
  0, 4032, 0, 1075576832, 0, 960, 0, 1610612736, 0, 448,
  0, 268435456, 0, 224, 0, 0, 0, 224, 0, 0,
  0, 224, 0, 0, 0, 128, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 768, 786432, 33040, 0, 256, 4060073984, 16777215, 0, 4026532800,
  4294967295, 536870911, 4194271232, 4227859455, 4294967295, 134217727, 4294967040, 4292870207, 4294967295, 134217727,
  4294965248, 4294492223, 4294967295, 33554431, 4294966784, 4294967295, 4294967295, 134217727, 0, 0,
  0, 0, 0, 0, 0, 0,
);

fn land_bit(x: i32, y: i32) -> f32 {
  let col = (x + 128) % 128;
  let i = u32(clamp(y, 0, 63) * 128 + col);
  return f32((LAND[i >> 5u] >> (i & 31u)) & 1u);
}

struct Screen {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
}

@vertex
fn vs_screen(@builtin(vertex_index) i: u32) -> Screen {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return Screen(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 1.0, 1.0), uv);
}

@fragment
fn fs_bake(in: Screen) -> @location(0) vec4f {
  let foot = fwidth(in.uv.y) * 3.14159;
  let lon = (in.uv.x - 0.5) * TAU;
  let lat = (0.5 - in.uv.y) * 3.14159;
  let p = vec3f(sin(lon) * cos(lat), sin(lat), cos(lon) * cos(lat));

  // Coastline: Natural Earth 2.8 degree mask, refined by fractal noise.
  let warp = vec2f(fbm(p * 9.0, 4, foot * 9.0), fbm(p * 9.0 + 40.0, 4, foot * 9.0)) - 0.5;
  let g = vec2f(in.uv.x * 128.0, in.uv.y * 64.0) - 0.5 + warp * 2.4;
  let c = vec2<i32>(floor(g));
  let f = smoothstep(vec2f(0.0), vec2f(1.0), fract(g));
  let mask = mix(
    mix(land_bit(c.x, c.y), land_bit(c.x + 1, c.y), f.x),
    mix(land_bit(c.x, c.y + 1), land_bit(c.x + 1, c.y + 1), f.x),
    f.y,
  );
  let rough = fbm(p * 26.0, 6, foot * 26.0);
  let land = smoothstep(0.44, 0.56, mask + (rough - 0.5) * 0.7);

  // Weather: warped bands, storm tracks near 50 degrees, clear subtropics.
  let spin = vec3f(p.x + lat * 0.6 * p.z, p.y * 1.7, p.z - lat * 0.6 * p.x);
  let w1 = fbm(spin * 3.1 + 7.0, 5, foot * 3.1);
  let w2 = fbm(spin * 3.1 + 29.0, 5, foot * 3.1);
  let sky = fbm(spin * 4.4 + vec3f(w1, w2, w1 - w2) * 3.4, 8, foot * 4.4);
  let deg = abs(lat) * 57.29578;
  let wet = 0.075 * exp(-deg * deg / 90.0) + 0.1 * exp(-(deg - 54.0) * (deg - 54.0) / 260.0)
    - 0.06 * exp(-(deg - 24.0) * (deg - 24.0) / 110.0);
  let cloud = smoothstep(0.5, 0.74, sky + wet);

  let lon_deg = lon * 57.29578;
  let arid = max(
    smoothstep(-22.0, -10.0, lon_deg) * (1.0 - smoothstep(62.0, 82.0, lon_deg)),
    smoothstep(110.0, 118.0, lon_deg) * (1.0 - smoothstep(140.0, 148.0, lon_deg)) * step(lat, 0.0),
  );
  let belt = exp(-(deg - 24.0) * (deg - 24.0) / 120.0);
  let dry = clamp(belt * (0.4 + 0.75 * arid) + (rough - 0.5) * 0.9, 0.0, 1.0);

  let town = fbm(p * 34.0 + 5.0, 3, foot * 34.0);
  let grain = noise(p * 210.0);
  let live = (1.0 - smoothstep(48.0, 62.0, deg)) * (1.0 - 0.85 * dry);
  let city = land * live * smoothstep(0.46, 0.68, town) * smoothstep(0.4, 0.8, grain);
  return vec4f(land, cloud, city, dry);
}

// ---------------------------------------------------------------------------
// Deep-space background
// ---------------------------------------------------------------------------

@fragment
fn fs_sky(in: Screen) -> @location(0) vec4f {
  let ndc = vec2f(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
  let lens = (ndc - vec2f(cam.pan_x, cam.pan_y)) / cam.focal;
  let d = normalize(cam.forward + cam.right * lens.x * cam.aspect + cam.up * lens.y);
  let q = vec2f(ndc.x * cam.aspect, ndc.y);
  var c = vec3f(0.0007, 0.0014, 0.0042);

  // Inside matter: a soft teal field around the atom.
  c += (MINT * 0.008 + BLUE * 0.012) * exp(-dot(q, q) * 0.7) * cam.alpha_a;
  // Solar system: Milky Way haze behind the star band.
  let lat = dot(d, vec3f(-0.854, 0.52, 0.0));
  let dust = fbm(d * 3.2 + 3.0, 4, 0.0);
  let lane = smoothstep(0.42, 0.66, fbm(d * vec3f(5.0, 7.0, 5.0) + 11.0, 4, 0.0));
  let band = exp(-lat * lat * 22.0) * (0.35 + dust);
  c += vec3f(0.016, 0.017, 0.03) * band * (1.0 - 0.8 * lane * exp(-lat * lat * 90.0)) * cam.alpha_b;
  // Intergalactic: violet and blue depth.
  let far = max(cam.alpha_c, cam.alpha_d);
  c += (vec3f(0.006, 0.004, 0.02) * dust + vec3f(0.001, 0.006, 0.012) * lane) * far;
  // Finale: glow behind the emblem and light on the horizon.
  let e = q - vec2f(0.0, 0.33);
  let hush = cam.finale * (1.0 - cam.implode);
  c += (CYAN * 0.011 + BLUE * 0.006) * exp(-dot(e, e) * 1.9) * hush;
  c += mix(MINT, BLUE, clamp(in.uv.x * 1.3 - 0.15, 0.0, 1.0)) * 0.014 * exp(-abs(ndc.y + 0.5) * 7.0) * hush;
  return vec4f(c, 1.0);
}

// ---------------------------------------------------------------------------
// Solid geometry: spheres and bonds
// ---------------------------------------------------------------------------

struct Solid {
  @builtin(position) pos: vec4f,
  @location(0) n: vec3f,
  @location(1) p: vec3f,
  @location(2) @interpolate(flat) id: u32,
  @location(3) aux: f32,
}

fn sphere_normal(vid: u32) -> vec3f {
  let a = f32(vid % (SPHERE_U + 1u)) / f32(SPHERE_U) * TAU;
  let b = f32(vid / (SPHERE_U + 1u)) / f32(SPHERE_U / 2u) * TAU * 0.5;
  return vec3f(cos(a) * sin(b), cos(b), sin(a) * sin(b));
}

fn hidden() -> Solid {
  return Solid(vec4f(0.0, 0.0, 2.0, 1.0), vec3f(0.0), vec3f(0.0), 0u, 0.0);
}

@vertex
fn vs_body(@builtin(vertex_index) vid: u32, @builtin(instance_index) id: u32) -> Solid {
  let r = bodies.r[id];
  if (r < 0.0002) { return hidden(); }
  let n = sphere_normal(vid);
  let p = bodies.pos[id] + n * r;
  return Solid(project(p), n, p, id, 0.0);
}

fn site(n: u32) -> vec4f {
  let q = vec3f(site_x(n), site_y(n), site_z(n));
  let inside = in_gem(q.x, q.y, q.z);
  let born = ramp(0.0, 0.22, cam.zoom + 0.42 - length(q) * 0.07) * cam.alpha_a;
  let sway = phonon(q.x, q.y, q.z, cam.time);
  return vec4f((q + vec3f(0.4, 0.8, 0.45) * sway) * cam.scale_a, select(0.0, born, inside));
}

@vertex
fn vs_site(@builtin(vertex_index) vid: u32, @builtin(instance_index) id: u32) -> Solid {
  let s = site(id);
  // Atoms between the lens and the subject shrink away instead of clipping.
  let gap = dot(s.xyz - cam.eye, cam.forward);
  let r = 0.19 * cam.scale_a * s.w * smoothstep(0.35, 1.15, gap);
  if (r < 0.0002) { return hidden(); }
  let a = f32(vid % 19u) / 18.0 * TAU;
  let b = f32(vid / 19u) / 10.0 * TAU * 0.5;
  let n = vec3f(cos(a) * sin(b), cos(b), sin(a) * sin(b));
  let p = s.xyz + n * r;
  return Solid(project(p), n, p, 64u, phonon(s.x, s.y, s.z, cam.time) * 10.0);
}

@vertex
fn vs_bond(@builtin(vertex_index) vid: u32, @builtin(instance_index) id: u32) -> Solid {
  let n = (id / 16u) * 8u + (id >> 2u) % 4u;
  let k = id & 3u;
  let d = vec3f(
    select(-1.0, 1.0, k < 2u),
    select(-1.0, 1.0, k == 0u || k == 2u),
    select(-1.0, 1.0, k == 0u || k == 3u),
  ) * 0.57735;
  let q = vec3f(site_x(n), site_y(n), site_z(n));
  let e = q + d;
  if (!in_gem(q.x, q.y, q.z) || !in_gem(e.x, e.y, e.z)) { return hidden(); }
  let s = site(n);
  let gap = dot(s.xyz - cam.eye, cam.forward);
  let r = 0.052 * cam.scale_a * s.w * smoothstep(0.35, 1.15, gap);
  if (r < 0.0001) { return hidden(); }
  let tip = (e + vec3f(0.4, 0.8, 0.45) * phonon(e.x, e.y, e.z, cam.time)) * cam.scale_a;
  let a = f32(vid >> 1u) / 10.0 * TAU;
  let u = normalize(cross(d, vec3f(0.31, 0.92, 0.11)));
  let normal = u * cos(a) + cross(d, u) * sin(a);
  let along = f32(vid & 1u);
  let p = mix(s.xyz, tip, along) + normal * r;
  return Solid(project(p), normal, p, 65u, along + dot(q, vec3f(0.9, 0.54, 0.72)) * 0.9);
}

fn rotate_y(v: vec3f, a: f32) -> vec3f {
  return vec3f(v.x * cos(a) + v.z * sin(a), v.y, v.z * cos(a) - v.x * sin(a));
}

fn untilt(v: vec3f, a: f32) -> vec3f {
  return vec3f(v.x * cos(a) + v.y * sin(a), v.y * cos(a) - v.x * sin(a), v.z);
}

fn ring_density(q: f32) -> f32 {
  var d = smoothstep(1.24, 1.3, q) * (1.0 - smoothstep(2.27, 2.3, q));
  d *= mix(0.22, 1.0, smoothstep(1.5, 1.56, q));
  d *= 1.0 - 0.96 * smoothstep(1.945, 1.955, q) * (1.0 - smoothstep(2.03, 2.04, q));
  d *= 1.0 - 0.9 * smoothstep(2.2, 2.206, q) * (1.0 - smoothstep(2.222, 2.228, q));
  return d * (0.66 + 0.34 * noise(vec3f(q * 46.0, 3.0, 1.0))) * (0.8 + 0.2 * noise(vec3f(q * 170.0, 9.0, 1.0)));
}

fn shade_earth(n: vec3f, v: vec3f, l: vec3f, m: vec3f, uv: vec2f, du: vec2f, dv: vec2f) -> vec3f {
  let ground = textureSampleGrad(planet_tex, planet_smp, uv, du, dv);
  let drift = vec2f(cam.time * 0.0014, 0.0);
  let cloud = textureSampleGrad(planet_tex, planet_smp, uv + drift, du, dv).g;
  let ndl = dot(n, l);
  let ndv = max(dot(n, v), 0.0);
  let day = smoothstep(-0.09, 0.22, ndl) * max(ndl * 0.85 + 0.15, 0.0);

  let lat = abs(m.y);
  let forest = mix(vec3f(0.018, 0.062, 0.016), vec3f(0.07, 0.09, 0.028), smoothstep(0.3, 0.75, lat));
  let sand = vec3f(0.42, 0.25, 0.11);
  var soil = mix(forest, sand, smoothstep(0.32, 0.72, ground.a));
  let ice = smoothstep(0.88, 0.94, lat + (ground.a - 0.3) * 0.08);
  soil = mix(soil, vec3f(0.72, 0.8, 0.88), ice);
  let shelf = smoothstep(0.0, 0.5, ground.r);
  let sea = mix(vec3f(0.004, 0.022, 0.082), vec3f(0.015, 0.11, 0.17), shelf);
  let h = normalize(l + v);
  let glint = pow(max(dot(n, h), 0.0), 140.0) * 1.1 + pow(max(dot(n, h), 0.0), 18.0) * 0.07;
  var c = mix(sea, soil, ground.r) * day * 1.75;
  c += vec3f(1.0, 0.82, 0.6) * glint * (1.0 - ground.r) * (1.0 - cloud) * smoothstep(0.0, 0.2, ndl);
  let dusk = mix(vec3f(1.0, 0.42, 0.18), vec3f(1.0), smoothstep(0.0, 0.3, ndl));
  c = mix(c, vec3f(0.86, 0.92, 1.0) * dusk * day * 1.35, cloud * 0.92);
  let night = 1.0 - smoothstep(-0.14, 0.06, ndl);
  c += vec3f(1.0, 0.56, 0.2) * ground.b * night * (1.0 - 0.85 * cloud) * 2.2;
  c += vec3f(0.002, 0.005, 0.012) * night;
  // Rayleigh in-scatter thickens toward the limb.
  let limb = pow(1.0 - ndv, 3.2);
  c += vec3f(0.12, 0.42, 1.0) * (0.05 + 1.25 * limb) * smoothstep(-0.18, 0.35, ndl);
  return c;
}

@fragment
fn fs_solid(in: Solid) -> @location(0) vec4f {
  let n = normalize(in.n);
  let v = normalize(cam.eye - in.p);
  let ndv = max(dot(n, v), 0.0);
  let t = cam.time;
  let nx = dpdx(in.n);
  let ny = dpdy(in.n);
  let foot = length(nx) + length(ny);

  if (in.id < 12u || in.id > 63u) {
    // Matter: camera-space key light, wrap diffuse, glass rim.
    let key = normalize(cam.up * 0.75 + cam.right * 0.55 - cam.forward * 0.7);
    let wrap = max(dot(n, key) * 0.6 + 0.4, 0.0);
    let spec = pow(max(dot(n, normalize(key + v)), 0.0), 48.0);
    let rim = pow(1.0 - ndv, 2.6);
    if (in.id == 64u) {
      let hot = max(in.aux, 0.0);
      let base = mix(vec3f(0.016, 0.06, 0.14), vec3f(0.03, 0.2, 0.2), hot);
      let fill = pow(max(dot(n, normalize(cam.right * -0.9 - cam.up * 0.35)), 0.0), 3.0);
      let c = base * (0.3 + 1.5 * wrap) + vec3f(1.1, 1.3, 1.4) * spec * 1.7
        + mix(BLUE, CYAN, 0.5 + 0.5 * n.y) * rim * 1.15 + BLUE * fill * 0.3 + MINT * hot * 0.18;
      return vec4f(c, 1.0);
    }
    if (in.id == 65u) {
      let run = sin(in.aux * 1.0 - t * 2.6);
      let pulse = pow(max(run, 0.0), 6.0);
      let c = vec3f(0.01, 0.05, 0.11) * (0.4 + wrap) + CYAN * rim * 0.4 + mix(BLUE * 0.3, MINT * 1.9, pulse) * (0.35 + 0.65 * ndv) + spec;
      return vec4f(c, 1.0);
    }
    let proton = (in.id & 1u) == 0u;
    let base = select(vec3f(0.05, 0.2, 0.62), vec3f(0.9, 0.13, 0.05), proton);
    let edge = select(vec3f(0.2, 0.8, 1.3), vec3f(1.5, 0.5, 0.16), proton);
    let quark = noise(n * 2.6 + vec3f(t * 1.6, f32(in.id) * 9.0, -t));
    let glow = smoothstep(0.4, 0.85, quark);
    let c = base * (0.16 + 1.3 * wrap) + edge * (rim * 1.5 + glow * 0.55) + vec3f(1.0, 0.95, 0.9) * spec * 1.5;
    return vec4f(c, 1.0);
  }

  let kind = bodies.kind[in.id];
  if (kind == 2u) {
    // Sun: boiling granules, supergranule network, limb darkening.
    let swirl = fbm(n * 4.0 + t * 0.06, 4, foot * 4.0);
    let warp = vec3f(swirl * 3.0, t * 0.22, -t * 0.16);
    let cells = 1.0 - abs(2.0 * noise(n * 22.0 + warp) - 1.0);
    let fine = fbm(n * 48.0 + warp * 2.5, 3, foot * 48.0);
    let spot = smoothstep(0.62, 0.7, fbm(n * 3.4 + vec3f(11.0, 0.0, t * 0.02), 5, foot * 3.4));
    let vein = smoothstep(0.42, 0.72, swirl);
    let heat = clamp(0.12 + 0.34 * cells + 0.42 * fine + 0.45 * vein - 0.75 * spot, 0.02, 1.4);
    let c = mix(vec3f(0.62, 0.05, 0.004), vec3f(1.0, 0.42, 0.075), smoothstep(0.15, 0.8, heat))
      + vec3f(0.9, 0.62, 0.3) * pow(heat, 5.0) * 0.8;
    let limb = 0.35 + 0.65 * sqrt(ndv);
    return vec4f(c * (0.25 + 1.05 * heat) * limb + vec3f(1.5, 0.36, 0.05) * pow(1.0 - ndv, 3.0) * 0.8, 1.0);
  }

  let l = normalize(bodies.pos[12] - bodies.pos[in.id]);
  let ndl = dot(n, l);
  let day = smoothstep(-0.05, 0.16, ndl) * max(ndl, 0.0) + 0.012;
  if (kind == 5u) {
    // Analytic map gradients: no seam at the date line.
    let spin = -(t * 0.12 + 1.2);
    let m = rotate_y(untilt(n, 0.409), spin);
    let mx = rotate_y(untilt(nx, 0.409), spin);
    let my = rotate_y(untilt(ny, 0.409), spin);
    let uv = vec2f(atan2(m.x, m.z) / TAU + 0.5, 0.5 - asin(clamp(m.y, -1.0, 1.0)) / (TAU * 0.5));
    let flat2 = max(m.x * m.x + m.z * m.z, 0.0004);
    let ku = 1.0 / (flat2 * TAU);
    let kv = -2.0 / (sqrt(flat2) * TAU);
    let du = vec2f((m.z * mx.x - m.x * mx.z) * ku, mx.y * kv);
    let dv = vec2f((m.z * my.x - m.x * my.z) * ku, my.y * kv);
    return vec4f(shade_earth(n, v, l, m, uv, du, dv), 1.0);
  }

  var c = vec3f(0.3);
  if (kind == 7u || kind == 8u) {
    let ringed = kind == 8u;
    let m = rotate_y(untilt(n, select(0.05, 0.466, ringed)), t * 0.1);
    let curl = fbm(m * vec3f(5.0, 14.0, 5.0) + vec3f(t * 0.05, 0.0, 0.0), 5, foot * 9.0) - 0.5;
    let y = m.y + curl * select(0.085, 0.02, ringed);
    let bands = 0.5 + 0.5 * sin(y * select(23.0, 30.0, ringed) + 1.6 * sin(y * 9.0));
    let thin = noise(vec3f(y * 38.0, 2.0, 5.0));
    if (ringed) {
      c = mix(vec3f(0.48, 0.28, 0.11), vec3f(0.82, 0.6, 0.33), bands * 0.65 + thin * 0.35);
      // Ring shadow on the cloud tops.
      let up = vec3f(-0.4493, 0.8934, 0.0);
      let s = -dot(n, up) / dot(l, up);
      if (s > 0.0) { c *= 1.0 - 0.8 * ring_density(length(n + l * s)); }
    } else {
      c = mix(vec3f(0.3, 0.1, 0.035), vec3f(0.78, 0.6, 0.42), smoothstep(0.1, 0.9, bands * 0.65 + thin * 0.35));
      c = mix(c, vec3f(0.55, 0.62, 0.7), smoothstep(0.75, 0.95, abs(m.y)) * 0.6);
      let e = (vec2f(atan2(m.x, m.z), m.y + 0.36) + curl * 0.05) / vec2f(0.34, 0.13);
      let storm = 1.0 - smoothstep(0.55, 1.0, length(e));
      c = mix(c, vec3f(0.85, 0.16, 0.05), storm * 0.9);
    }
  } else if (kind == 9u) {
    c = mix(vec3f(0.3, 0.72, 0.78), vec3f(0.5, 0.88, 0.9), smoothstep(-0.4, 0.8, n.x));
  } else if (kind == 10u) {
    let wisps = fbm(n * vec3f(1.6, 7.0, 1.6) + 9.0, 5, foot * 7.0);
    c = mix(vec3f(0.04, 0.13, 0.62), vec3f(0.22, 0.5, 1.0), smoothstep(0.4, 0.75, wisps));
  } else {
    let q = n * 4.0 + f32(in.id) * 7.0;
    let rock = fbm(q, 6, foot * 4.0);
    let pit = smoothstep(0.58, 0.7, fbm(q * 2.7 + 5.0, 3, foot * 11.0));
    var tone = vec3f(0.34, 0.33, 0.32);
    if (kind == 3u) { tone = vec3f(0.42, 0.34, 0.28); }
    if (kind == 4u) { tone = vec3f(0.95, 0.72, 0.38); }
    if (kind == 6u) { tone = vec3f(0.72, 0.24, 0.09); }
    if (kind == 12u) { tone = vec3f(0.85, 0.7, 0.25); }
    if (kind == 13u) { tone = vec3f(0.75, 0.82, 0.9); }
    if (kind == 14u) { tone = vec3f(0.9, 0.55, 0.18); }
    c = tone * (0.45 + 1.1 * smoothstep(0.25, 0.7, rock)) * (1.0 + 0.35 * pit);
    if (kind == 6u) { c = mix(c, vec3f(0.9), smoothstep(0.93, 0.96, abs(n.y))); }
    let air = select(0.0, 1.0, kind == 4u || kind == 14u);
    c += tone * air * pow(1.0 - ndv, 2.5) * 0.8;
  }
  let haze = select(0.0, 1.0, kind > 6u && kind < 11u);
  c = c * day * 1.4 + mix(c, vec3f(0.3, 0.6, 1.0), 0.5) * haze * pow(1.0 - ndv, 3.0) * smoothstep(-0.15, 0.4, ndl) * 0.7;
  return vec4f(c, 1.0);
}

// ---------------------------------------------------------------------------
// Translucent sheets: glows, atmosphere, rings, galactic disc, cosmic horizon
// ---------------------------------------------------------------------------

struct Sheet {
  @builtin(position) pos: vec4f,
  @location(0) p: vec3f,
  @location(1) uv: vec2f,
  @location(2) @interpolate(flat) id: u32,
}

@vertex
fn vs_sheet(@builtin(vertex_index) vid: u32, @builtin(instance_index) id: u32) -> Sheet {
  let uv = vec2f(f32(vid & 1u), f32(vid >> 1u)) * 2.0 - 1.0;
  var c = vec3f(0.0);
  var a = cam.right;
  var b = cam.up;
  var on = 0.0;
  var size = 1.0;
  if (id == 0u) {
    size = 0.42 * cam.scale_a;
    on = cam.alpha_a * (1.0 - ramp(-0.1, 0.35, cam.zoom));
  } else if (id == 1u) {
    c = bodies.pos[12];
    size = bodies.r[12] * 5.0;
    on = cam.alpha_b;
  } else if (id == 2u) {
    c = bodies.pos[15];
    let r = bodies.r[15];
    let d = distance(c, cam.eye);
    size = r * 1.32 / sqrt(max(1.0 - r * r / (d * d), 0.05));
    on = select(0.0, 1.0, r > 0.004);
    // Face the eye, not the image plane, so the silhouette stays centred.
    let f = (c - cam.eye) / d;
    a = normalize(cross(f, cam.up));
    b = cross(a, f);
  } else if (id == 3u) {
    c = bodies.pos[18];
    size = bodies.r[18] * 2.32;
    a = vec3f(0.8934, 0.4493, 0.0);
    b = vec3f(0.0, 0.0, 1.0);
    on = select(0.0, 1.0, size > 0.01);
  } else if (id == 4u) {
    c = -cam.focus_c * cam.scale_c;
    size = 1.5 * cam.scale_c;
    a = vec3f(1.0, 0.0, 0.0);
    b = vec3f(0.0, 0.0, 1.0);
    on = cam.alpha_c;
  } else {
    size = 1.45 * cam.scale_d;
    on = cam.alpha_d * ramp(9.6, 10.1, cam.zoom);
  }
  let p = c + (a * uv.x + b * uv.y) * size;
  let pos = select(vec4f(0.0, 0.0, 2.0, 1.0), project(p), on > 0.001);
  return Sheet(pos, p, uv, id);
}

@fragment
fn fs_sheet(in: Sheet) -> @location(0) vec4f {
  let t = cam.time;
  let ray = normalize(in.p - cam.eye);
  if (in.id == 0u) {
    let r = length(in.uv);
    let fade = max(1.0 - r, 0.0);
    let g = exp(-r * 9.0) * 1.5 + 0.16 * exp(-r * 3.2);
    let on = cam.alpha_a * (1.0 - ramp(-0.1, 0.35, cam.zoom));
    return vec4f((vec3f(1.0, 0.42, 0.16) * exp(-r * 9.0) + vec3f(0.16, 0.5, 1.0) * 0.32 * exp(-r * 3.0)) * g * fade * on, 0.0);
  }
  if (in.id == 1u) {
    let r = length(in.uv) * 5.0;
    let a = atan2(in.uv.y, in.uv.x);
    let q = vec3f(cos(a) * 2.6, sin(a) * 2.6, r * 0.35 - t * 0.12);
    let plume = 0.45 + 1.1 * noise(q) * noise(q * 2.7 + 5.0) * 2.0;
    let edge = max(1.0 - r * 0.2, 0.0);
    let glow = 0.55 * exp(-(r - 1.0) * 3.4) * plume + 0.12 * edge * edge * edge * plume / max(r, 0.6);
    return vec4f(mix(vec3f(1.0, 0.26, 0.04), vec3f(1.0, 0.6, 0.26), exp(-(r - 1.0) * 2.0)) * glow * cam.alpha_b, 0.0);
  }
  if (in.id == 2u) {
    // Single-scatter limb: density from the ray's closest approach.
    let c = bodies.pos[15];
    let r = bodies.r[15];
    let s = dot(c - cam.eye, ray);
    let q = cam.eye + ray * s - c;
    let h = length(q) / r - 1.0;
    let n = q / max(length(q), 0.0001);
    let sun = dot(n, normalize(bodies.pos[12] - c));
    let lit = smoothstep(-0.28, 0.35, sun);
    let thin = exp(-max(h, 0.0) * 34.0);
    let thick = exp(-max(h, 0.0) * 90.0);
    let blue = vec3f(0.09, 0.4, 1.0) * thin * 1.15 + vec3f(0.35, 0.8, 1.0) * thick * 0.9;
    let gold = vec3f(1.0, 0.36, 0.1) * thick * exp(-sun * sun * 60.0) * 0.7;
    let far = max(1.0 - length(in.uv), 0.0);
    return vec4f((blue * lit + gold) * smoothstep(0.0, 0.1, far) * cam.alpha_b, 0.0);
  }
  if (in.id == 3u) {
    let q = length(in.uv) * 2.32;
    let d = ring_density(q);
    let l = normalize(bodies.pos[12] - bodies.pos[18]);
    let o = (in.p - bodies.pos[18]) / bodies.r[18];
    let s = dot(o, l);
    let away = length(o - l * s);
    let lit = select(0.02 + 0.98 * smoothstep(0.94, 1.03, away), 1.0, s > 0.0);
    let glow = 0.5 + 0.8 * pow(max(dot(ray, l), 0.0), 4.0);
    let c = mix(vec3f(0.5, 0.35, 0.2), vec3f(0.92, 0.76, 0.54), smoothstep(1.4, 1.9, q));
    return vec4f(c * d * lit * glow * 0.8, d * 0.72);
  }
  if (in.id == 4u) {
    // Galactic disc: diffuse starlight, H II glow, and absorbing dust lanes.
    let q = in.uv * 1.5;
    let r = length(q);
    let bar = t * 0.1;
    let phase = atan2(q.y, q.x) - spiral_phase(r) - bar;
    let c0 = vec2f(cos(bar), sin(bar));
    let along = vec2f(dot(q, c0), dot(q, vec2f(-c0.y, c0.x)));
    let w = vec3f(q * 5.0, 0.0);
    let turb = fbm(w + fbm(w * 1.7, 3, 0.0) * 1.6, 5, 0.0);
    let arm = pow(0.5 + 0.5 * cos(2.0 * phase + (turb - 0.5) * 2.2), 2.2);
    let disc = exp(-r * 3.1) * (1.0 - smoothstep(0.95, 1.45, r));
    let outer = ramp(0.1, 0.32, r);
    let lane = pow(0.5 + 0.5 * cos(2.0 * phase - 1.15 + (turb - 0.5) * 3.0), 5.0) * smoothstep(0.38, 0.62, turb) * outer;
    let bulge = exp(-dot(along * vec2f(5.0, 11.0), along * vec2f(5.0, 11.0))) + 0.8 * exp(-r * r * 90.0);
    var c = mix(vec3f(0.42, 0.34, 0.4), vec3f(0.16, 0.4, 1.0), arm) * disc * (0.12 + 0.95 * arm * (0.4 + turb)) * outer;
    c += vec3f(1.0, 0.17, 0.32) * pow(arm, 3.0) * smoothstep(0.56, 0.74, turb) * disc * 0.9 * outer;
    c += vec3f(0.08, 0.7, 0.5) * pow(arm, 2.0) * smoothstep(0.55, 0.7, 1.0 - turb) * disc * 0.35 * outer;
    c += vec3f(1.0, 0.6, 0.26) * (bulge * 1.1 + 0.16 * exp(-r * 7.0));
    let shade = lane * 0.8 * exp(-r * 0.9);
    // Fade while the lens is inside the disc plane.
    let near = smoothstep(0.05, 0.9, distance(in.p, cam.eye));
    return vec4f(c * 1.7 * (1.0 - shade) * near * cam.alpha_c, shade * near * cam.alpha_c);
  }
  // Cosmic horizon: last-scattering glow at the edge of the observable sphere.
  let s = dot(-cam.eye, ray);
  let q = cam.eye + ray * s;
  let b = length(q) / cam.scale_d;
  let mottled = 0.6 + 0.8 * noise(normalize(q) * 9.0);
  let rim = exp(-abs(b - 1.03) * select(26.0, 9.0, b < 1.03));
  let on = cam.alpha_d * ramp(9.6, 10.1, cam.zoom);
  let c = mix(vec3f(0.1, 0.24, 0.9), vec3f(0.85, 0.3, 0.42), smoothstep(0.85, 1.08, b));
  return vec4f(c * rim * mottled * 0.17 * on, 0.0);
}

// ---------------------------------------------------------------------------
// Orbit arcs: the same Kepler functions that move the planets in Wasm
// ---------------------------------------------------------------------------

struct Arc {
  @builtin(position) pos: vec4f,
  @location(0) color: vec3f,
  @location(1) side: f32,
}

fn orbit_point(id: u32, u: f32) -> vec3f {
  let a = bodies.axis[id];
  let e = bodies.ecc[id];
  let i = bodies.incl[id];
  let n = bodies.node[id];
  let w = bodies.peri[id];
  return (vec3f(orbit_x(a, e, i, n, w, u), orbit_y(a, e, i, w, u), orbit_z(a, e, i, n, w, u)) - cam.focus_b) * cam.scale_b;
}

@vertex
fn vs_arc(@builtin(vertex_index) vid: u32, @builtin(instance_index) k: u32) -> Arc {
  let id = 13u + k / 192u;
  let seg = f32(k % 192u);
  let end = f32(vid >> 1u);
  let side = f32(vid & 1u) * 2.0 - 1.0;
  let u0 = bodies.anomaly[id];
  let start = orbit_point(id, u0 - seg / 192.0 * TAU);
  let c0 = project(start);
  let c1 = project(orbit_point(id, u0 - (seg + 1.0) / 192.0 * TAU));
  let on = cam.alpha_b * ramp(3.15, 3.5, cam.zoom);
  if (min(c0.w, c1.w) < 0.05 || on < 0.004) { return Arc(vec4f(0.0, 0.0, 2.0, 1.0), vec3f(0.0), 0.0); }
  let res = vec2f(cam.aspect, 1.0) * cam.view_h * 0.5;
  let d = normalize((c1.xy / c1.w - c0.xy / c0.w) * res + vec2f(0.00001, 0.0));
  let c = mix(c0, c1, end);
  let wide = max(cam.view_h / 900.0, 1.0) * 1.5;
  let off = vec2f(-d.y, d.x) * side * wide / res * c.w;
  let trail = 1.0 - (seg + end) / 192.0;
  let tint = mix(vec3f(0.95, 0.62, 0.35), vec3f(0.24, 0.6, 1.0), clamp(f32(id - 13u) / 5.0, 0.0, 1.0));
  let glow = 0.09 + 0.75 * trail * trail * trail;
  // The line starts clear of its own planet and rings.
  let clear = smoothstep(2.0, 7.0, distance(start, bodies.pos[id]) / max(bodies.r[id], 0.0001));
  return Arc(vec4f(c.xy + off, c.zw), tint * glow * on * clear * smoothstep(0.6, 2.6, c.w), side);
}

@fragment
fn fs_arc(in: Arc) -> @location(0) vec4f {
  return vec4f(in.color * (1.0 - in.side * in.side), 0.0);
}

// ---------------------------------------------------------------------------
// Particles: additive HDR sprites with motion streaks
// ---------------------------------------------------------------------------

struct Mote {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) color: vec3f,
  @location(2) @interpolate(flat) half_len: f32,
}

@vertex
fn vs_mote(@builtin(vertex_index) vid: u32, @builtin(instance_index) i: u32) -> Mote {
  let none = Mote(vec4f(0.0, 0.0, 2.0, 1.0), vec2f(0.0), vec3f(0.0), 0.0);
  let light = vec3f(parts.cr[i], parts.cg[i], parts.cb[i]);
  if (light.r + light.g + light.b < 0.004) { return none; }
  let p = vec3f(parts.rx[i], parts.ry[i], parts.rz[i]);
  let c = project(p);
  if (c.w < 0.06) { return none; }
  let ndc = c.xy / c.w;
  if (max(abs(ndc.x), abs(ndc.y)) > 1.25) { return none; }

  let res = vec2f(cam.aspect, 1.0) * cam.view_h * 0.5;
  // Sprites below the pixel floor keep their energy, not their size.
  let least = max(cam.view_h / 900.0, 1.0) * 1.05;
  let want = parts.size[i] * cam.focal * res.y / c.w;
  let r = clamp(want, least, cam.view_h * 0.02);
  let energy = min(want * want / (r * r), 1.0);

  let tail = project(p - vec3f(parts.sx[i], parts.sy[i], parts.sz[i]));
  var travel = (ndc - tail.xy / max(tail.w, 0.06)) * res;
  let len = length(travel);
  let axis = select(vec2f(1.0, 0.0), travel / max(len, 0.0001), len > 0.3);
  let half_px = min(len, cam.view_h * 0.16) * 0.5;
  let corner = vec2f(f32(vid & 1u), f32(vid >> 1u)) * 2.0 - 1.0;
  let local = vec2f(corner.x * (r + half_px), corner.y * r);
  let shift = axis * (local.x - half_px) + vec2f(-axis.y, axis.x) * local.y;
  let near = smoothstep(0.08, 0.5, c.w);
  let spread = 1.0 / (1.0 + half_px * 0.55 / r);
  return Mote(vec4f((ndc + shift / res) * c.w, c.zw), local / r, light * energy * near * spread, half_px / r);
}

@fragment
fn fs_mote(in: Mote) -> @location(0) vec4f {
  let d = vec2f(max(abs(in.uv.x) - in.half_len, 0.0), in.uv.y);
  let f = max(1.0 - dot(d, d), 0.0);
  return vec4f(in.color * f * f, 0.0);
}
