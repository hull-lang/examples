@group(0) @binding(0) var<storage, read> cam: FlightSlab;
@group(0) @binding(1) var<storage, read> worlds: BodiesSlab;
@group(0) @binding(2) var<storage, read> system_state: SystemSlab;
@group(0) @binding(3) var<storage, read> pool: ParticlesSlab;
@group(0) @binding(4) var<storage, read> stars: StarsSlab;
@group(0) @binding(5) var<storage, read> patches: PatchesSlab;
@group(0) @binding(6) var<storage, read> chart_nodes: ChartNodesSlab;
@group(0) @binding(7) var<storage, read> map_state: MapStateSlab;
@group(0) @binding(8) var pbr_albedo_rough: texture_2d_array<f32>;
@group(0) @binding(10) var pbr_normal_ao: texture_2d_array<f32>;
@group(0) @binding(9) var wrap_smp: sampler;
@group(0) @binding(11) var shade_map: texture_depth_2d;
@group(0) @binding(12) var shade_test: sampler_comparison;
@group(0) @binding(50) var wisps: texture_2d<f32>;
@group(0) @binding(13) var cells: texture_3d<f32>;
@group(0) @binding(14) var ocean_c0: texture_2d<f32>;
@group(0) @binding(15) var ocean_c1: texture_2d<f32>;
@group(0) @binding(20) var ocean_c2: texture_2d<f32>;
@group(0) @binding(37) var light_field: texture_2d<f32>;
@group(0) @binding(38) var shafts: texture_2d<f32>;
@group(0) @binding(39) var shaft_output: texture_storage_2d<rgba16float, write>;
@group(0) @binding(21) var mirror_map: texture_2d<f32>;
@group(0) @binding(22) var linear_smp: sampler;
@group(0) @binding(23) var clouds: texture_2d<f32>;
@group(0) @binding(34) var scene_depth: texture_depth_multisampled_2d;
@group(0) @binding(44) var scene_color: texture_multisampled_2d<f32>;
@group(0) @binding(41) var single_depth: texture_depth_2d;
@group(0) @binding(35) var cloud_limit: texture_2d<f32>;
@group(0) @binding(45) var transmittance: texture_2d<f32>;
@group(0) @binding(46) var multiple: texture_2d<f32>;
@group(0) @binding(47) var sky_lut: texture_2d<f32>;
@group(0) @binding(48) var aerial_lut: texture_3d<f32>;
const TAU = 6.283185307;
const NEAR = 0.00002;
const HIDDEN = vec4f(0.0, 0.0, -1.0, 1.0);
const PATCH_CELLS = 24u;
const PATCH_COLS = PATCH_CELLS + 1u;
const TILE = PATCH_COLS + 4u;
const SAMPLES = PATCH_COLS * PATCH_COLS;
struct Sample {
  point: vec4f, // unit direction, signed height
  normal: vec2u, // packed unit normal + curvature occlusion (w * 0.5)
  parent: vec2u,
}
struct Tile {
  address: vec4u,
  bounds: vec4f, // centre of radial interval, half-height
  samples: array<Sample, SAMPLES>,
}
@group(0) @binding(16) var<storage, read_write> bake_tiles: array<Tile>;
@group(0) @binding(17) var<storage, read> terrain: array<Tile>;
var<workgroup> lattice: array<f32, TILE * TILE>;
var<workgroup> low: atomic<i32>;
var<workgroup> high: atomic<i32>;
struct IndexedDraw {
  indices: u32,
  count: u32,
  first: u32,
  base: u32,
  instance: u32,
}
@group(0) @binding(24) var<storage, read_write> tile_draws: array<IndexedDraw>;
@group(0) @binding(25) var<storage, read_write> tile_output: array<u32>;
@group(0) @binding(26) var<storage, read> tile_ids: array<u32>;
fn project(offset: vec3f) -> vec4f {
  // Infinite reversed Z from the lens (2 cm) to outermost moons.
  return vec4f(
    dot(offset, cam.right) * cam.focal / cam.aspect,
    dot(offset, cam.up) * cam.focal,
    NEAR,
    dot(offset, cam.forward),
  );
}
fn center(j: u32) -> vec3f {
  return (worlds.pos[j] - worlds.pos[cam.home]) - cam.normal * (worlds.radius[cam.home] + cam.height);
}
// Match surface_height in bodies.hull. Orbit and collision
// resolve the weights of the actual body, including satellites.
fn surface_height(j: u32, n: vec3f) -> f32 {
  return planet_height(worlds.key[j], n.x, n.y, n.z,
    worlds.morph_ridge[j], worlds.morph_canyon[j], worlds.morph_karst[j],
    worlds.morph_mesa[j], worlds.morph_crater[j], worlds.morph_caldera[j],
    worlds.morph_shelf[j], worlds.morph_warp[j]);
}
fn detail(uv: vec2f, level: f32) -> vec4f {
  return textureSampleLevel(wisps, wrap_smp, uv, level);
}
fn cell(p: vec3f) -> vec4f {
  return textureSampleLevel(cells, wrap_smp, p, 0.0);
}
fn cube_dir(face: u32, u: f32, v: f32) -> vec3f {
  return normalize(vec3f(cube_dir_x(face, u, v), cube_dir_y(face, u, v), cube_dir_z(face, u, v)));
}
fn aurora_rgb(hue: f32, sat: f32) -> vec3f {
  let k = fract(hue + vec3f(1.0, 0.6666667, 0.3333333)) * 6.0;
  let c = clamp(abs(k - 3.0) - 1.0, vec3f(0.0), vec3f(1.0));
  let rgb = mix(vec3f(1.0), c, sat);
  return rgb * rgb;
}
// Physics-driven lower & upper auroral emission bands spanning the full
// atomic/molecular emission spectrum from gas chemistry, UV flux, and seed.
fn aurora_palette(j: u32) -> mat2x3f {
  let key = worlds.key[j];
  let uv = saturate(0.5 + 0.65 * (system_state.spectrum.b - system_state.spectrum.r));
  let abs_t = length(worlds.absorber_tau[j]);
  let ray_t = length(worlds.rayleigh_tau[j]);
  let chem = saturate(abs_t / max(0.05, ray_t + abs_t));
  let hydrocarbon = select(0.0, 0.37, worlds.liquid[j] == 3u);
  // Uniform full-circle hue wheel shifted by gas chemistry & stellar UV.
  let h_lo = fract(rand_key(key, 171u) + 0.31 * chem + 0.27 * uv + hydrocarbon);
  let gap = 0.16 + 0.32 * rand_key(key, 173u);
  let h_hi = fract(h_lo + select(-gap, gap, rand_key(key, 172u) > 0.5));
  let lower = aurora_rgb(h_lo, 0.90) * 1.18;
  let upper = aurora_rgb(h_hi, 0.94) * 1.02;
  return mat2x3f(lower, upper);
}
struct SurfaceVertex {
  @builtin(position) @invariant clip: vec4f,
  @location(0) p: vec3f,
  @location(1) radial: vec3f,
  @location(2) elevation: f32,
  @location(3) normal: vec4f,
  @location(4) lighting: vec3f, // rain, swash or lava exposure, solar transmission, terrain shadow
  @location(5) domain: vec3f, // ocean current or diffuse sky irradiance
}
const GOLDEN = 1.618033989;
const ROTATE = mat2x2f(0.8, -0.6, 0.6, 0.8);
const LOD_SHIFT = 0.694242;
// Rotate the planet frame off the cube axes. Each rock octave uses a
// different pair of overlapping planes without a face-edge switch.
const AX = vec3f(0.8, 0.0, 0.6);
const AY = vec3f(-0.36, 0.8, 0.48);
const AZ = vec3f(-0.48, -0.6, 0.64);
const XYZ = mat3x3f(AX, AY, AZ);
const YZX = mat3x3f(AY, AZ, AX);
const ZXY = mat3x3f(AZ, AX, AY);
struct Screen {
  @builtin(position) pos: vec4f,
  @location(0) q: vec2f,
}
@vertex
fn vs_screen(@builtin(vertex_index) i: u32) -> Screen {
  let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  return Screen(vec4f(q, 0.0, 1.0), q * vec2f(cam.aspect, 1.0));
}
fn sight(q: vec2f) -> vec3f {
  return normalize(cam.forward * cam.focal + cam.right * q.x + cam.up * q.y);
}
// The top and bottom rays cross the camera dome at different heights.
// Use one meniscus for reflections, refraction and the water column so
// the whole view never changes medium at a single depth threshold.
fn immersion(ray: vec3f) -> f32 {
  if (cam.submerged <= 0.0 || cam.submerged >= 1.0) { return cam.submerged; }
  let column = dome_depth((cam.wave_h - cam.height) * 1000.0, dot(ray, cam.normal), dot(ray, cam.right), cam.time);
  return smoothstep(-0.104, 0.104, column);
}
// Reflect the incident spectrum after eye adaptation. Keep the primary
// directional light and the photographed exposure of the origin.
fn daylight(j: u32) -> vec3f {
  if ((system_state.sx | system_state.sy | system_state.sz) == 0 || j >= 24u) {
    return system_state.light;
  }
  let flux = worlds.insolation[j];
  let root = sqrt(flux);
  let exposure = 0.78 + 0.44 * root / (1.0 + root);
  return mix(system_state.light, worlds.star_flux[j] / flux, 0.5) * exposure;
}
fn phase_hg(mu: f32, g: f32) -> f32 {
  let denom = 1.0 + g * g - 2.0 * g * mu;
  return (1.0 - g * g) * inverseSqrt(denom * denom * denom);
}
fn transmitted_sun(n: vec3f) -> vec3f {
  let flat = cam.sun - n * dot(n, cam.sun);
  return flat * 0.75 + n * sqrt(max(0.0, 1.0 - 0.5625 * dot(flat, flat)));
}
// Reserve a guard band for the reflected rays displaced by waves at
// the edge of the lens. Cull and sample the same wider camera.
const MIRROR_SCALE = 0.76;
fn in_projection(p: vec3f, bound: f32, scale: f32) -> bool {
  let clip = project(p);
  let focal = cam.focal * scale;
  let aspect = vec2f(cam.aspect, 1.0);
  let allowance = bound * sqrt(aspect * aspect + focal * focal);
  return clip.w + bound > NEAR && all(abs(clip.xy * aspect * scale) <= clip.w * aspect + allowance);
}
const TERRAIN_SPAN = vec2f(11.0, 9.5);
const TERRAIN_RANGE = 76.0;
// The light axes are independent of the camera's heading. Quantize the
// projected planet-space centre, then move the small residual back into
// the camera-relative frame so we keep sub-metre precision at the reef.
fn light_space(p: vec3f) -> vec3f {
  let light = cam.sun;
  let focus = cam.tangent * 5.0 - cam.normal * max(0.0, cam.height);
  let axis = select(vec3f(0, 1, 0), vec3f(0, 0, 1), abs(light.y) > 0.985);
  let u = normalize(cross(axis, light));
  let v = cross(light, u);
  let radius = worlds.radius[cam.home];
  let eye = (cam.normal - cam.shadow_anchor + cam.remainder) * radius + cam.normal * cam.height;
  let origin = vec2f(dot(eye, u), dot(eye, v));
  let centre = origin + vec2f(dot(focus, u), dot(focus, v));
  let texel = 2.0 * TERRAIN_SPAN / cam.shadow_size;
  let snapped = floor(centre / texel) * texel;
  let xy = vec2f(dot(p, u), dot(p, v)) + (origin - snapped);
  return vec3f(xy / TERRAIN_SPAN, 0.5 - dot(p - focus, light) / TERRAIN_RANGE);
}
// Keep the fade continuous through corners and across both depth planes.
fn shadow_weight(q: vec3f) -> f32 {
  let w = 1.0 - smoothstep(vec3f(0.71, 0.71, 0.82), vec3f(1.0),
    abs(vec3f(q.xy, q.z * 2.0 - 1.0)));
  return w.x * w.y * w.z;
}
// Fade the sun-space map into the longer terrain rays at its actual
// boundary. Random rotation removes coherent PCF steps at grazing angles.
fn visibility(p: vec3f, n: vec3f, pixel: vec2f, distant: f32) -> f32 {
  let dist_p = length(p);
  let reach = max(cam.height, dist_p);
  if (reach >= 12.0) { return distant; }
  let ndl = dot(n, cam.sun);
  if (ndl <= 0.0) { return 0.0; }
  let slope = 1.0 - saturate(ndl);
  let q = light_space(p + n * ((8.0 + 28.0 * slope) / cam.shadow_size));
  // A mountain summit can still be close when the camera crosses
  // the 12 km pass cutoff. Fade on both distance and eye altitude.
  let distance = smoothstep(6.0, 12.0, reach);
  let weight = shadow_weight(q) * (1.0 - distance);
  if (weight <= 0.0) { return distant; }
  let uv = vec2f(0.5, -0.5) * q.xy + 0.5;
  let z = q.z - (0.00010 + 0.00024 * slope);
  let ign = fract(52.9829189 * fract(dot(floor(pixel), vec2f(0.06711056, 0.00583715))));
  let axis = vec2f(cos(TAU * ign), sin(TAU * ign)) * (1.15 + distance * 1.1) / cam.shadow_size;
  let spin = mat2x2f(axis, vec2f(-axis.y, axis.x));
  let iso = TERRAIN_SPAN.yx / max(TERRAIN_SPAN.x, TERRAIN_SPAN.y);
  let a = (spin * vec2f(0.245, 0.612)) * iso;
  if (cam.view_h > 1440.0) {
    let tap = textureSampleCompareLevel(shade_map, shade_test, uv + a, z)
      + textureSampleCompareLevel(shade_map, shade_test, uv - a, z);
    return mix(distant, tap * 0.5, weight);
  }
  let b = (spin * vec2f(0.842, -0.365)) * iso;
  let tap = textureSampleCompareLevel(shade_map, shade_test, uv + a, z)
    + textureSampleCompareLevel(shade_map, shade_test, uv - a, z)
    + textureSampleCompareLevel(shade_map, shade_test, uv + b, z)
    + textureSampleCompareLevel(shade_map, shade_test, uv - b, z);
  return mix(distant, tap * 0.25, weight);
}
fn bearing(up: vec3f, angle: f32) -> vec3f {
  let seed = select(vec3f(0, 1, 0), vec3f(1, 0, 0), abs(up.y) > 0.93);
  let a = normalize(cross(seed, up));
  return a * cos(angle) + cross(up, a) * sin(angle);
}
// Giant cloud colours mix in OKLab before illumination.
fn lab_rgb(lab: vec3f) -> vec3f {
  let lms = vec3f(lab.x + 0.39633778 * lab.y + 0.21580376 * lab.z,
                  lab.x - 0.10556135 * lab.y - 0.06385417 * lab.z,
                  lab.x - 0.08948418 * lab.y - 1.29148555 * lab.z);
  let v = lms * lms * lms;
  return max(vec3f(0.0), vec3f(dot(v, vec3f(4.0767417,-3.3077116,0.23096993)),
                               dot(v, vec3f(-1.268438,2.6097574,-0.3413194)),
                               dot(v, vec3f(-0.00419609,-0.7034186,1.7076147))));
}
struct CloudCamera {
  forward: vec4f, // previous basis and focal length
  right: vec4f,   // previous aspect
  up: vec4f,      // Bayer phase, negative for a full refresh
  delta: vec4f,   // current eye minus previous eye, km
  texel: vec4f,   // exact history spacing, including rounded dimensions
}
@group(0) @binding(51) var<uniform> history_cam: CloudCamera;
@group(0) @binding(52) var fresh_light: texture_2d<f32>;
@group(0) @binding(53) var fresh_depth: texture_2d<f32>;
