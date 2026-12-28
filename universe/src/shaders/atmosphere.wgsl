// @hull-structs "../sim/main.hull"

// Hillaire, A Scalable and Production Ready Sky and Atmosphere Rendering
// Technique (2020). Distances and inverse lengths use the simulation's km.
// The two material tables depend on the body alone. Sky and aerial
// radiance integrate all stars with the current eye and view directions.
@group(0) @binding(0) var<storage, read> cam: FlightSlab;
@group(0) @binding(1) var<storage, read> worlds: BodiesSlab;
@group(0) @binding(2) var<storage, read> system_state: SystemSlab;
@group(0) @binding(3) var linear_smp: sampler;
@group(0) @binding(4) var transmittance: texture_2d<f32>;
@group(0) @binding(5) var multiple: texture_2d<f32>;
@group(0) @binding(6) var table_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var aerial_out: texture_storage_3d<rgba16float, write>;

const INV_SPHERE = 0.07957747155;

fn air_top() -> f32 {
  return select(32.0, 72.0, worlds.climate[cam.home] == 7u);
}

fn horizon(radius: f32, h: f32) -> f32 {
  return -sqrt(max(0.0, h * (2.0 * radius + h))) / (radius + h);
}

// First and last points on the atmosphere chord. Clip the near side
// against the eye, the far side against an opaque ground intersection.
fn chord(mu: f32, h: f32) -> vec2f {
  let r = worlds.radius[cam.home];
  let t = air_top();
  let b = -(r + h) * mu;
  let outer = b * b + (t - h) * (2.0 * r + t + h);
  if (outer <= 0.0) { return vec2f(0.0); }
  let bottom = b * b - h * (2.0 * r + h);
  let start = max(0.0, b - sqrt(outer));
  let end = select(b + sqrt(outer), b - sqrt(max(0.0, bottom)), b > 0.0 && bottom > 0.0);
  return vec2f(start, max(start, end));
}

struct Medium {
  rayleigh: vec3f,
  mie: vec3f,
  extinction: vec3f,
}

fn gas(h: f32) -> Medium {
  let j = cam.home;
  let hr = worlds.air_scale_km[j];
  let hm = worlds.haze_scale_km[j];
  let ray = worlds.rayleigh_tau[j] * (exp(-h / hr) / hr);
  let aerosol = worlds.aerosol_tau[j] * (exp(-h / hm) / hm);
  let soot = mix(1.0, 0.26, worlds.lava_flag[j]);
  let mie = aerosol * soot * mix(0.58 + 0.41 * worlds.haze[j], vec3f(0.78, 0.34, 0.16), 0.75 * worlds.lava_flag[j]);
  let layer = saturate(1.0 - abs(h / hr - 2.45) * 0.63);
  let ozone = worlds.absorber_tau[j] * (layer * 0.63 / hr);
  return Medium(ray, mie, ray + aerosol + ozone);
}

// Height and elevation use a square-root mapping at surface and horizon.
// A below-horizon lookup never interpolates through the planet.
fn solar_beam(mu: f32, h: f32) -> vec3f {
  let edge = horizon(worlds.radius[cam.home], h);
  let uv = sqrt(max(vec2f(0.0), vec2f((mu - edge) / (1.0 - edge), h / air_top())));
  let depth = textureSampleLevel(transmittance, linear_smp, uv, 0.0).rgb;
  return depth * smoothstep(edge - 0.006, edge + 0.006, mu);
}

@compute @workgroup_size(8, 8)
fn bake_transmittance(@builtin(global_invocation_id) id: vec3u) {
  let uv = (vec2f(id.xy) + 0.5) / vec2f(textureDimensions(table_out));
  let r = worlds.radius[cam.home];
  let h = uv.y * uv.y * air_top();
  let mu = mix(horizon(r, h), 1.0, uv.x * uv.x);
  let b = (r + h) * mu;
  let distance = sqrt(b * b + (air_top() - h) * (2.0 * r + h + air_top())) - b;
  // Cluster samples at the lower end of the chord. The closest point
  // moves from the observer to the midpoint for an orbital tangent.
  let closest = saturate(-b / distance);
  var tau = vec3f(0.0);
  var start = 0.0;
  for (var i = 1u; i <= 32u; i++) {
    let u = f32(i) / 32.0;
    let end = distance * (u * u + 2.0 * closest * u * (1.0 - u));
    let d = 0.5 * (start + end);
    let alt = sqrt((r + h) * (r + h) + d * (d + 2.0 * b)) - r;
    tau += gas(max(0.0, alt)).extinction * (end - start);
    start = end;
  }
  textureStore(table_out, id.xy, vec4f(exp(-tau), 1.0));
}

struct Bounce {
  light: vec3f,
  fraction: vec3f,
}

// Unit incident irradiance. Compute angularly averaged single scattering
// and the response to an isotropic unit field along the same ray.
fn bounce(i: u32, sun: vec3f, h: f32) -> Bounce {
  let y = (f32(i) + 0.5) * 0.125 - 1.0;
  let xz = sqrt(1.0 - y * y);
  let phi = f32(i) * 2.39996323;
  let ray = vec3f(cos(phi) * xz, y, sin(phi) * xz);
  let eye = vec3f(0.0, worlds.radius[cam.home] + h, 0.0);
  let r = worlds.radius[cam.home];
  let ds = chord(ray.y, h).y * 0.125;
  var through = vec3f(1.0);
  var light = vec3f(0.0);
  var fraction = vec3f(0.0);
  for (var i = 0u; i < 8u; i++) {
    let p = eye + ray * ((f32(i) + 0.5) * ds);
    let alt = max(0.0, length(p) - r);
    let m = gas(alt);
    let t = exp(-ds * m.extinction);
    let transfer = through * (1.0 - t) * (m.rayleigh + m.mie) / max(m.extinction, vec3f(1e-7));
    light += transfer * solar_beam(dot(normalize(p), sun), alt) * INV_SPHERE;
    fraction += transfer;
    through *= t;
  }
  if (ray.y < horizon(r, h)) {
    let mu = dot(normalize(eye + ray * (ds * 8.0)), sun);
    let ground = mix(worlds.rock_lo[cam.home], worlds.rock_hi[cam.home], 0.44);
    light += through * ground * solar_beam(mu, 0.0) * (max(0.0, mu) / 3.14159265);
  }
  return Bounce(light, fraction);
}

// Give each of the sixteen incident directions its own lane. A group
// covers four texels. Reduce in the same order as the spherical sequence.
var<workgroup> directions: array<Bounce, 64>;

@compute @workgroup_size(16, 2, 2)
fn bake_multiple(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let uv = (vec2f(id.yz) + 0.5) / vec2f(textureDimensions(table_out));
  let mu = uv.x * 2.0 - 1.0;
  let sun = vec3f(sqrt(1.0 - mu * mu), mu, 0.0);
  directions[lane] = bounce(id.x, sun, uv.y * uv.y * air_top());
  workgroupBarrier();
  if (id.x != 0u) { return; }
  var second = vec3f(0.0);
  var ratio = vec3f(0.0);
  for (var i = 0u; i < 16u; i++) {
    second += directions[lane + i].light;
    ratio += directions[lane + i].fraction;
  }
  let psi_ms = second / max(vec3f(0.001), 16.0 - ratio);
  textureStore(table_out, id.yz, vec4f(psi_ms, 1.0));
}

fn source(up: vec3f, h: f32, ray: vec3f, sun: vec3f, visible: f32, m: Medium) -> vec3f {
  let mu = dot(up, sun);
  let angle = dot(ray, sun);
  let g = 0.78;
  let base = max(0.001, 1.0 + g * g - 2.0 * g * angle);
  let phase_m = (1.0 - g * g) * inverseSqrt(base * base * base);
  let phase_r = 0.75 * (1.0 + angle * angle);
  let psi = textureSampleLevel(multiple, linear_smp, vec2f(mu * 0.5 + 0.5, sqrt(h / air_top())), 0.0).rgb;
  let direct = (m.rayleigh * phase_r + m.mie * (min(1.0, phase_m) + visible * max(0.0, phase_m - 1.0))) * INV_SPHERE;
  return direct * solar_beam(mu, h) + (m.rayleigh + m.mie) * psi;
}

struct Path {
  light: vec3f,
  through: vec3f,
}

// Analytic integration for a homogeneous segment avoids an energy
// overshoot in the lower atmosphere even along a near-tangent ray.
fn advance(path: Path, p: vec3f, ray: vec3f, ds: f32) -> Path {
  let h = max(0.0, length(p) - worlds.radius[cam.home]);
  let m = gas(h);
  let up = normalize(p);
  let t = exp(-m.extinction * ds);
  var emission = source(up, h, ray, cam.sun, cam.sun_visible, m) * system_state.light * system_state.power;
  if (system_state.star_count > 1) {
    emission += source(up, h, ray, cam.sun2, cam.companion_visible, m) * system_state.light2 * system_state.power2;
  }
  let integral = (1.0 - t) / max(m.extinction, vec3f(1e-7));
  return Path(path.light + path.through * emission * integral * 4.6, path.through * t);
}

@compute @workgroup_size(8, 6)
fn sky_view(@builtin(global_invocation_id) id: vec3u) {
  let uv = (vec2f(id.xy) + 0.5) / vec2f(textureDimensions(table_out));
  let h = max(0.0, cam.height);
  let r = worlds.radius[cam.home];
  let edge = horizon(r, h);
  let y = 2.0 * uv.y - 1.0;
  let mu = mix(edge, sign(y), y * y);
  let phi = uv.x * 6.28318531;
  let tangent = cam.tangent * cos(phi) + cross(cam.tangent, cam.normal) * sin(phi);
  let ray = cam.normal * mu + tangent * sqrt(max(0.0, 1.0 - mu * mu));
  let arc = chord(mu, h);
  if (arc.y <= arc.x) {
    textureStore(table_out, id.xy, vec4f(0, 0, 0, 1));
    return;
  }
  // Also handle rays that end at the surface. On those chords the
  // dense boundary layer is at the far end, including from high orbit.
  let closest = saturate((-(r + h) * mu - arc.x) / (arc.y - arc.x));
  let eye = cam.normal * (r + h);
  var path = Path(vec3f(0.0), vec3f(1.0));
  var start = arc.x;
  for (var i = 1u; i <= 16u; i++) {
    let u = f32(i) / 16.0;
    let end = mix(arc.x, arc.y, u * u + 2.0 * closest * u * (1.0 - u));
    let p = eye + ray * (0.5 * (start + end));
    path = advance(path, p, ray, end - start);
    start = end;
  }
  textureStore(table_out, id.xy, vec4f(path.light, dot(path.through, vec3f(0.33333333))));
}

// One thread integrates an entire column front-to-back. Quadratic depth
// retains sub-km resolution near the lens, including at the waterline.
@compute @workgroup_size(8, 8)
fn aerial_volume(@builtin(global_invocation_id) id: vec3u) {
  let xy = (vec2f(id.xy) + 0.5) / 16.0 - 1.0;
  let ray = normalize(cam.forward * cam.focal + cam.right * (cam.aspect * xy.x) - cam.up * xy.y);
  let h = max(0.0, cam.height);
  let eye = cam.normal * (worlds.radius[cam.home] + h);
  let arc = chord(dot(ray, cam.normal), h);
  var start = arc.x;
  var path = Path(vec3f(0.0), vec3f(1.0));
  for (var i = 0u; i < 32u; i++) {
    let u = f32(i) / 31.0;
    let end = max(start, min(arc.y, u * u * (160.0 + h)));
    if (end > start) {
      path = advance(path, eye + ray * (0.5 * (start + end)), ray, end - start);
    }
    textureStore(aerial_out, vec3u(id.xy, i), vec4f(path.light, dot(path.through, vec3f(0.33333333))));
    start = end;
  }
}
