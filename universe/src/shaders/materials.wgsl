// @hull-structs "../sim/main.hull"

// Linear albedo + perceptual roughness, tangent normal + cavity visibility.
// Each dispatch owns one mip of all four lithologies on the current body.
@group(0) @binding(0) var<storage, read> cam: FlightSlab;
@group(0) @binding(1) var<storage, read> worlds: BodiesSlab;
@group(0) @binding(2) var albedo_out: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(3) var normal_out: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(4) var albedo_in: texture_2d_array<f32>;
@group(0) @binding(5) var normal_in: texture_2d_array<f32>;
@group(0) @binding(6) var linear_smp: sampler;

// Value and analytic UV derivative of the same periodic field.
fn tile(uv: vec2f, cells: u32, key: u32) -> vec3f {
  let p = fract(uv) * f32(cells);
  let lo = vec2u(floor(p)) % cells;
  let hi = (lo + 1u) % cells;
  let s = fract(p);
  let t = s * s * (3.0 - 2.0 * s);
  let a = key + lo.y * 65537u;
  let b = key + hi.y * 65537u;
  let v00 = rand_key(a + lo.x, 1u);
  let v10 = rand_key(a + hi.x, 1u);
  let v01 = rand_key(b + lo.x, 1u);
  let v11 = rand_key(b + hi.x, 1u);
  let bottom = mix(v00, v10, t.x);
  let top = mix(v01, v11, t.x);
  let d = vec2f(mix(v10 - v00, v11 - v01, t.y), top - bottom);
  return vec3f(mix(bottom, top, t.y), d * (6.0 * f32(cells)) * s * (1.0 - s));
}

// Compact, periodic impact profiles. Only the circular bowl and rim
// contribute, so overlapping generations never share a boundary.
fn pit(uv: vec2f, count: u32, key: u32) -> vec3f {
  let p = fract(uv) * f32(count);
  let site = vec2u(p);
  let k = key + site.x + 65537u * site.y;
  let r = 0.09 + 0.23 * rand_key(k, 3u);
  let delta = fract(p) - 0.5 + 0.22 * (vec2f(rand_key(k, 1u), rand_key(k, 2u)) - 0.5);
  let d = length(delta) / r;
  let bowl = 1.0 - smoothstep(0.0, 0.86, d);
  let wall = smoothstep(0.0, 0.53, d) * (1.0 - smoothstep(0.53, 0.9, d));
  let apron = smoothstep(0.76, 0.96, d) * (1.0 - smoothstep(0.96, 1.2, d));
  return vec3f(bowl, delta / r * (0.84 * wall - 0.14 * apron));
}

@compute @workgroup_size(8, 8)
fn bake_materials(@builtin(global_invocation_id) id: vec3u) {
  let j = u32(cam.home);
  let key = worlds.key[j] ^ (id.z * 1840573u);
  let uv = (vec2f(id.xy) + 0.5) / vec2f(textureDimensions(albedo_out));
  let warp = tile(uv, 6u, key);
  let p = uv + 0.039 * vec2f(warp.x, tile(uv, 9u, key ^ 41u).x);
  let grit = tile(uv, 107u, key ^ 17u);
  let grain = tile(p, 37u, key ^ 37u);
  let mineral = saturate(0.5 + 0.68 * (warp.x - 0.5) + 0.47 * (grain.x - 0.5) + 0.21 * (grit.x - 0.5));
  var color = mix(worlds.rock_lo[j], worlds.rock_hi[j], mineral);
  var face = vec2f(0.0);
  var ao = 1.0;
  var rough = 0.78 + 0.14 * grit.x;
  if (id.z < 2u) {
    let streak = tile(uv * vec2f(5.0, 1.0), 12u, key);
    let jfield = tile(p * vec2f(3.0, 1.0), 7u, key ^ 811u);
    let joint = jfield.x - 0.5;
    let cut = (1.0 - smoothstep(0.0, 0.055, abs(joint))) * (0.25 + 0.55 * streak.x);
    let ffield = tile(vec2f(p.x - p.y, p.x + p.y), 9u, key ^ 713u);
    let facet = ffield.x - 0.5;
    let cleft = (1.0 - smoothstep(0.0, 0.048, abs(facet))) * grain.x * 0.75;
    let walls = smoothstep(vec2f(-0.075), vec2f(0.075), vec2f(joint, facet)) * 2.0 - 1.0;
    let bevel = walls * (vec2f(0.08, 0.065) + vec2f(0.24 * cut, 0.18 * cleft));
    let along = jfield.yz * vec2f(3.0, 1.0);
    let across = vec2f(ffield.y + ffield.z, ffield.z - ffield.y);
    face = along * (bevel.x * inverseSqrt(4.0 + dot(along, along)))
      + across * (bevel.y * inverseSqrt(4.0 + dot(across, across)));
    ao = (0.88 + 0.12 * mineral) * (1.0 - 0.24 * cut) * (1.0 - 0.18 * cleft);
    rough = 0.74 + 0.17 * grain.x + 0.12 * max(cut, cleft);
    if (id.z == 1u) {
      let bed = tile(p * vec2f(1.0, 4.0), 6u, key ^ 223u);
      let seam = (1.0 - smoothstep(0.0, 0.1, abs(bed.x - 0.45))) * (0.24 + 0.76 * warp.x);
      let edge = smoothstep(0.39, 0.51, bed.x) * 2.0 - 1.0;
      face = 0.64 * face + vec2f(0.006, 0.024) * bed.yz * (0.68 + edge * seam * 3.5);
      color = mix(color, worlds.accent[j], 0.19 * bed.x + 0.13 * streak.x);
      ao *= 1.0 - 0.41 * seam;
    } else {
      color *= 1.0 - 0.64 * worlds.lava_flag[j];
    }
    face += 0.00132 * grit.yz + 0.0028 * grain.yz;
  } else if (id.z == 2u) {
    if (worlds.pressure_bar[j] <= 0.003 || worlds.morph_crater[j] > 0.6) {
      let impact = pit(p, 8u, key) + pit(p + 0.33, 21u, key ^ 581u) + pit(p, 41u, key ^ 277u);
      ao = exp(-0.58 * impact.x);
      face = 1.18 * impact.yz + 0.0014 * grit.yz + 0.0024 * grain.yz;
      rough = 0.94 + 0.04 * grain.x;
    } else if (worlds.morph_mesa[j] > 0.38) {
      let phase = 6.2831853 * (uv.y * 22.0 + uv.x * 2.0 + 0.48 * warp.x);
      face = vec2f(0.009, 0.105) * cos(phase) + 0.00065 * grit.yz;
      color = mix(worlds.rock_hi[j], worlds.accent[j], 0.32 + 0.046 * sin(phase));
      rough = 0.88 + 0.08 * grit.x;
    } else {
      let scree = 0.52 * warp.x + 0.32 * grain.x + 0.16 * grit.x;
      ao = 0.80 + 0.18 * scree;
      face = 0.0055 * grain.yz + 0.0014 * grit.yz;
      rough = 0.86 + 0.08 * grit.x;
    }
  } else {
    let phase = 6.2831853 * (uv.y * 8.0 + uv.x + 0.62 * warp.x);
    let drift = 0.7 * pow(0.5 + 0.5 * sin(phase), 3.0) + 0.3 * grain.x;
    face = vec2f(0.024, 0.215) * cos(phase) * drift + 0.00051 * grit.yz + 0.00083 * grain.yz;
    ao = 0.93 + 0.07 * drift;
    let snow_lo = mix(vec3f(0.64, 0.72, 0.78), worlds.air[j] * 0.38 + vec3f(0.54), 0.48);
    let snow_hi = mix(vec3f(0.88, 0.92, 0.96), worlds.haze[j] * 0.22 + vec3f(0.78), 0.35);
    color = mix(snow_lo, snow_hi, drift);
    rough = 0.82 + 0.1 * grit.x;
  }
  let normal = normalize(vec3f(-face, 1.0));
  let pigment = (0.89 + 0.22 * grit.x) * (0.47 + 0.53 * ao);
  textureStore(albedo_out, id.xy, id.z, vec4f(saturate(color * pigment), clamp(rough, 0.09, 1.0)));
  textureStore(normal_out, id.xy, id.z, vec4f(0.5 + 0.5 * normal, ao));
}

@compute @workgroup_size(8, 8)
fn filter_materials(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(albedo_out);
  if (any(id.xy >= size)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
  let pigment = textureSampleLevel(albedo_in, linear_smp, uv, id.z, 0.0);
  let rock = textureSampleLevel(normal_in, linear_smp, uv, id.z, 0.0);
  let n = rock.xyz * 2.0 - 1.0;
  // Unresolved normal variance broadens the microfacet lobe.
  let rough = sqrt(saturate(pigment.a * pigment.a + 0.48 * (1.0 - length(n))));
  textureStore(albedo_out, id.xy, id.z, vec4f(pigment.rgb, rough));
  textureStore(normal_out, id.xy, id.z, vec4f(0.5 + 0.5 * normalize(n), rock.a));
}

// Two independent ridged and diffuse signals for galactic dust, plasma
// filaments and polar curtains. Integrate only resolved frequencies for
// each mip. A planet change must never reseed a star or the Milky Way.
@group(0) @binding(7) var wisps_out: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn bake_wisps(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(wisps_out);
  if (any(id.xy >= size)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
  let wind = vec2f(tile(uv, 5u, 71u).x, tile(uv, 7u, 233u).x);
  let q = uv + 0.049 * (wind - 0.5);
  var field = vec2f(0.0);
  var weight = 0.56;
  for (var i = 0u; i < 6u; i++) {
    let n = 7u << i;
    if (n >= size.x) { break; }
    let band = vec2f(tile(q, n, 113u + i).x, tile(q.yx, n, 703u + i).x);
    field += (band - 0.5) * (weight * (1.0 - smoothstep(0.36, 1.0, f32(n) / f32(size.x))));
    weight *= 0.59;
  }
  textureStore(wisps_out, id.xy, vec4f(0.5 + 1.24 * field, 0.85 - 2.4 * abs(field.y), wind.x));
}
