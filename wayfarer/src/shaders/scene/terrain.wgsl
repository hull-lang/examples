// Slot-stable GPU-cached CDLOD terrain
fn pack_normal(n: vec4f) -> vec2u {
  return vec2u(pack2x16snorm(n.xy), pack2x16snorm(vec2f(n.z, n.w * 0.5)));
}
fn unpack_normal(p: vec2u) -> vec4f {
  let a = unpack2x16snorm(p.x);
  let b = unpack2x16snorm(p.y);
  return vec4f(a.x, a.y, b.x, b.y * 2.0);
}
fn lattice_dir(pid: u32, col: u32, row: u32) -> vec3f {
  let xy = vec2f(f32(col) - 2.0, f32(row) - 2.0);
  let uv = vec2f(patches.u0[pid], patches.v0[pid]);
  let st = (uv * f32(PATCH_CELLS) + patches.size[pid] * xy) / f32(PATCH_CELLS);
  return cube_dir(patches.face[pid], st.x, st.y);
}
fn patch_normal(pid: u32, col: u32, row: u32, step: u32, r: f32) -> vec4f {
  let i = col + row * TILE;
  let pn = lattice_dir(pid, col, row);
  let ph = lattice[i];
  let an = lattice_dir(pid, col - step, row);
  let ah = lattice[i - step];
  let bn = lattice_dir(pid, col + step, row);
  let bh = lattice[i + step];
  let cn = lattice_dir(pid, col, row - step);
  let ch = lattice[i - step * TILE];
  let dn = lattice_dir(pid, col, row + step);
  let dh = lattice[i + step * TILE];
  let dx = (bn - an) * r + pn * (bh - ah);
  let dy = (dn - cn) * r + pn * (dh - ch);
  let normal = normalize(cross(dx, dy));
  let curve = (ah + bh + ch + dh - 4.0 * ph) / max(0.0001, length(dx) + length(dy));
  let sx = max(abs(bh - ph), abs(ph - ah)) / max(0.0001, 0.5 * length((bn - an) * r));
  let sy = max(abs(dh - ph), abs(ph - ch)) / max(0.0001, 0.5 * length((dn - cn) * r));
  let flatness = clamp(inverseSqrt(1.0 + sx * sx + sy * sy) / max(0.001, dot(pn, normal)), 0.52, 1.0);
  return vec4f(normal * flatness, clamp(1.0 - curve * 0.40, 0.62, 1.08));
}
// Levels 0..12 fit in 27 bits. An address includes the complete sector
// and slot: equal planet keys can have different stellar spectra.
fn tile_address(pid: u32) -> vec4u {
  let lod = patches.lod[pid];
  let xy = vec2u((vec2f(patches.u0[pid], patches.v0[pid]) + 1.0) / patches.size[pid]);
  let tile = ((2u + patches.face[pid]) << (2u * lod)) + (xy.x << lod) + xy.y - 1u;
  let sector = vec3i(system_state.sx, system_state.sy, system_state.sz);
  return vec4u(bitcast<vec3u>(sector), (u32(cam.home) << 27u) | tile);
}
// Four azimuths on a 5x5 lattice so children share the parent's 3x3 even sites.
const RANGES = vec3f(0.05, 0.16, 0.5);
var<workgroup> skyline: array<f32, 300>;
var<workgroup> open_sky: array<f32, 25>;
fn sky_sample(xy: vec2u, step: u32, stride: u32, limit: u32) -> f32 {
  let c = min(xy / step, vec2u(limit));
  let f = vec2f(xy - c * step) / f32(step);
  let i = c.x * stride + 5u * stride * c.y;
  return mix(mix(open_sky[i], open_sky[i + stride], f.x), mix(open_sky[i + 5u * stride], open_sky[i + 6u * stride], f.x), f.y);
}
fn survey_direction(pid: u32, i: u32) -> vec3f {
  let k = (i - TILE * TILE) / 12u;
  let xy = select(vec2f(vec2u(k % 5u, k / 5u) * (PATCH_CELLS / 4u)),
    vec2f(vec2u(i % TILE, i / TILE)) - 2.0, i < TILE * TILE);
  // Divide only after forming the exact dyadic grid coordinate.
  let uv = vec2f(patches.u0[pid], patches.v0[pid]);
  let st = (uv * f32(PATCH_CELLS) + patches.size[pid] * xy) / f32(PATCH_CELLS);
  let n = cube_dir(patches.face[pid], st.x, st.y);
  if (i < TILE * TILE) { return n; }
  let index = i - TILE * TILE;
  let tangent = bearing(n, f32((index / 3u) % 4u) * 0.25 * TAU);
  return normalize(n * worlds.radius[cam.home] + tangent * RANGES[index % 3u]);
}
// The host submits a bounded list of dirty leaves before culling
// repurposes tile_ids. The two passes never access it concurrently.
@compute @workgroup_size(128)
fn build_patches(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) id: u32) {
  let pid = tile_ids[group.x];
  if (id == 0u) {
    bake_tiles[patches.slot[pid]].address = tile_address(pid);
    atomicStore(&low, 2147483647); atomicStore(&high, -2147483647);
  }
  for (var i = id; i < TILE * TILE + 300u; i += 128u) {
    let n = survey_direction(pid, i); let h = surface_height(u32(cam.home), n);
    if (i < TILE * TILE) { lattice[i] = h; } else { skyline[i - TILE * TILE] = h; }
  }
  workgroupBarrier();
  if (id < 25u) {
    let s4 = PATCH_CELLS / 4u;
    let h = lattice[2u + (id % 5u) * s4 + (2u + (id / 5u) * s4) * TILE];
    var blocked = 0.0;
    for (var i = id * 12u; i < id * 12u + 12u; i += 3u) {
      let peak = max(0.0, max(max(skyline[i] - h, 0.0) / RANGES.x, max((skyline[i + 1u] - h) / RANGES.y, (skyline[i + 2u] - h) / RANGES.z)));
      blocked += peak * peak / (1.0 + peak * peak);
    }
    open_sky[id] = 1.0 - 0.205 * blocked;
  }
  var min_h = 100.0; var max_h = -100.0;
  for (var i = id; i < TILE * TILE; i += 128u) { min_h = min(min_h, lattice[i]); max_h = max(max_h, lattice[i]); }
  let slot = patches.slot[pid];
  atomicMin(&low, i32(floor(min_h * 10000.0))); atomicMax(&high, i32(ceil(max_h * 10000.0)));
  workgroupBarrier();
  if (id == 0u) {
    let bottom = f32(atomicLoad(&low)) * 0.0001; let top = f32(atomicLoad(&high)) * 0.0001;
    let center = lattice_dir(pid, TILE / 2u, TILE / 2u);
    bake_tiles[slot].bounds = vec4f(center * (worlds.radius[cam.home] + 0.5 * (top + bottom)), 0.5 * (top - bottom));
  }
  for (var i = id; i < SAMPLES; i += 128u) {
    let xy = vec2u(i % PATCH_COLS, i / PATCH_COLS);
    let col = xy.x + 2u;
    let row = xy.y + 2u;
    let at = col + row * TILE;
    let r = worlds.radius[cam.home];
    let sky = sky_sample(xy, PATCH_CELLS / 4u, 1u, 3u);
    var normal = patch_normal(pid, col, row, 1u, r); var parent = normal; var psky = sky;
    if (((xy.x | xy.y) & 1u) == 0u) { parent = patch_normal(pid, col, row, 2u, r); psky = sky_sample(xy, PATCH_CELLS / 2u, 2u, 1u); }
    normal.w *= sky; parent.w *= psky;
    bake_tiles[slot].samples[i] = Sample(vec4f(lattice_dir(pid, col, row), lattice[at]), pack_normal(normal), pack_normal(parent));
  }
}
// Bounds are reduced once at tile birth, including a two-sample halo.
// Compact each pass independently. Reflections can see off-screen cliffs,
// while terrain outside both frusta can still cast a shadow.
var<workgroup> draw_masks: array<atomic<u32>, 128>;
fn mark_tile(batch: u32, pid: u32) {
  atomicOr(&draw_masks[batch * 32u + pid / 32u], 1u << (pid % 32u));
}
fn classify_tile(pid: u32) {
  let receiver = 4096u + pid * 49u;
  tile_output[receiver] = 0u;
  if (any(terrain[patches.slot[pid]].address != tile_address(pid))) { return; }
  let bounds = terrain[patches.slot[pid]].bounds;
  let r = worlds.radius[cam.home];
  let n = normalize(bounds.xyz);
  let sea = (n - cam.normal) * r - cam.normal * cam.height;
  let height = length(bounds.xyz) - r;
  let p = sea + n * height * (1.0 - cam.orbit_lod);
  let extent = patches.span[pid] * 0.96 + 0.005;
  let bound = extent + bounds.w;
  if (in_projection(p, bound, 1.0)) {
    mark_tile(0u, pid);
    tile_output[receiver] = 1u;
  }
  if (cam.height < 12.0) {
    let light = light_space(p);
    // Distance from the light volume in kilometres. Z spans [0, 1].
    let outside = vec3f((abs(light.xy) - 1.0) * TERRAIN_SPAN, (abs(light.z - 0.5) - 0.5) * TERRAIN_RANGE);
    let d = max(outside, vec3f(0.0));
    if (dot(d, d) <= bound * bound) { mark_tile(1u, pid); }
  }
  if (worlds.ocean_flag[cam.home] < 0.5 || cam.height >= 36.0) { return; }
  if (height - bounds.w < 0.009 && in_projection(sea, extent, 1.0)) {
    mark_tile(2u, pid);
    tile_output[receiver] = 1u;
  }
  if (cam.height < 9.0 && cam.submerged < 1.0 && height + bounds.w > 0.0) {
    let mirrored = p - 2.0 * cam.normal * (dot(p, cam.normal) + cam.height);
    if (in_projection(mirrored, bound, MIRROR_SCALE)) { mark_tile(3u, pid); }
  }
}
// Keep patch order stable. Racing to append visible tiles changes the
// interpolation of shared edge samples, even with a stationary camera.
// Each lane packs one 32-patch word of one of the four Morton lists.
@compute @workgroup_size(128)
fn cull_tiles(@builtin(local_invocation_index) lane: u32) {
  for (var pid = lane; pid < patches._len; pid += 128u) { classify_tile(pid); }
  workgroupBarrier();
  let batch = lane / 32u;
  let word = lane % 32u;
  var offset = 0u;
  for (var i = batch * 32u; i < lane; i++) {
    offset += countOneBits(atomicLoad(&draw_masks[i]));
  }
  var bits = atomicLoad(&draw_masks[lane]);
  if (word == 31u) { tile_draws[batch].count = offset + countOneBits(bits); }
  while (bits != 0u) {
    tile_output[batch * 1024u + offset] = word * 32u + firstTrailingBit(bits);
    bits &= bits - 1u;
    offset++;
  }
}
// Keep the seafloor, material and surface opacity on one transition.
// Resolve local shading before terrain shadows enter at 12 km.
fn orbital_blend() -> f32 {
  return smoothstep(12.0, 36.0, cam.height);
}
fn surface_point(p: vec4f, radius: f32, is_sea: bool) -> vec3f {
  let base = (p.xyz - cam.normal) * radius - cam.normal * cam.height - cam.remainder * (radius + cam.height);
  var height = p.w * (1.0 - cam.orbit_lod);
  if (!is_sea && cam.height > 36.0) {
    let limb_fade = smoothstep(0.24, 0.62, saturate(dot(p.xyz, cam.normal)));
    height *= mix(1.0, limb_fade, smoothstep(36.0, 84.0, cam.height));
  }
  if (!is_sea && worlds.ocean_flag[cam.home] > 0.5 && height < 0.0) {
    height *= 1.0 - orbital_blend();
  }
  if (is_sea) {
    let sp = p.xyz * radius;
    let distance = length(base);
    let fade = 1.0 - smoothstep(1.2, 6.2, distance);
    height = 0.0;
    if (fade > 0.0) {
      if (worlds.lava_flag[cam.home] > 0.5) {
        height = wave_height(worlds.key[cam.home], sp.x, sp.y, sp.z, cam.time) * fade * 0.45;
      } else {
        let swell = sample_fft_cascade(sea_domain(sp), vec3f(0.0), p.xyz, 1.420, 0.0, ocean_c0);
        let squall = select(0.0, worlds.weather_intensity[cam.home], worlds.weather_kind[cam.home] == 1u);
        height = swell.dy * (1.0 + 0.68 * squall) * 0.001 * fade;
        // Only the lens patch needs Hull's exact tangent waterline.
        // Outside the blend, the FFT supplies the entire displacement.
        if (distance < 0.043) {
          let sea_level = cam.normal * radius;
          let elevation = dot(base, cam.normal);
          let offset = base - cam.normal * elevation;
          let gradient = waves_at(worlds.key[cam.home], sea_level.x, sea_level.y, sea_level.z, cam.time,
            true, offset.x, offset.y, offset.z);
          let waterline = cam.wave_h - cam.height - elevation + gradient;
          height = mix(waterline, height, smoothstep(0.012, 0.043, distance));
        }
      }
    }
  }
  return base + p.xyz * height;
}
fn parent_offset(vid: u32) -> u32 {
  let x = vid % PATCH_COLS;
  let y = vid / PATCH_COLS;
  let diag = select(1u, 0xffffffffu, ((x ^ y) & 2u) != 0u);
  return (x & 1u) + (y & 1u) * PATCH_COLS * diag;
}
fn patch_morph(n: vec3f, radius: f32, span: f32) -> f32 {
  // 2.86 + 0.817 < 3.70 < 4.06 < 2 * (2.86 - 0.817).
  let v = max(0.0, cam.height - 5.0);
  return smoothstep(3.70, 4.06, length(vec4f((n - cam.normal) * radius, 0.58 * v * v / (v + 1.8))) / span);
}
fn patch_sample(vid: u32, pid: u32, is_sea: bool) -> SurfaceVertex {
  let slot = patches.slot[pid];
  let radius = worlds.radius[cam.home];
  let sample = terrain[slot].samples[vid];
  let n = sample.point.xyz;
  let morph = patch_morph(n, radius, patches.span[pid]);
  var p = surface_point(sample.point, radius, is_sea);
  var h = sample.point.w;
  var normal = unpack_normal(sample.normal);
  if (morph > 0.0) {
    let offset = parent_offset(vid);
    // An even lattice vertex already lies at the parent position.
    // Only its coarser normal needs to enter the morph.
    var parent = unpack_normal(sample.parent);
    if (offset != 0u) {
      let a = terrain[slot].samples[vid - offset];
      let b = terrain[slot].samples[vid + offset];
      let mid = 0.5 * (surface_point(a.point, radius, is_sea) + surface_point(b.point, radius, is_sea));
      p = mix(p, mid, morph);
      h = mix(h, (a.point.w + b.point.w) * 0.5, morph);
      parent = (unpack_normal(a.parent) + unpack_normal(b.parent)) * 0.5;
    }
    normal = mix(normal, parent, morph);
  }
  let radial = p + (cam.normal + cam.remainder) * (radius + cam.height);
  return SurfaceVertex(project(p), p, radial / radius, h, normal, vec3f(0.0, 1.0, 1.0), vec3f(0.0));
}
@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32, @builtin(instance_index) pid: u32) -> @builtin(position) vec4f {
  return vec4f(light_space(patch_sample(vid, tile_ids[1024u + pid], false).p), 1.0);
}
fn treeline(j: u32, n: vec3f, h: f32) -> f32 {
  let lat = abs(dot(n, worlds.pole[j]));
  let limit = 1.52 + 0.23 * rand_key(worlds.bio_seed[j], 311u) - 0.43 * lat * lat;
  return (1.0 - smoothstep(0.59 * limit, limit, h)) * smoothstep(0.009, 0.043, h);
}
// Past the light frustum, compare four progressively longer sun rays
// against the same spherical relief as the collision and patch meshes.
const SUN_STEPS = vec4f(0.34, 0.96, 2.72, 7.70);
var<workgroup> sun_gaps: array<f32, 196>;
var<workgroup> sun_receiver: u32;
fn skyline_site(pid: u32, k: u32) -> vec4f {
  let point = terrain[patches.slot[pid]].samples[(PATCH_CELLS / 6u) * (k % 7u + k / 7u * PATCH_COLS)].point;
  let h = select(point.w, max(0.0, point.w), worlds.ocean_flag[cam.home] > 0.5);
  return vec4f(point.xyz, h);
}
fn sun_weight(site: vec4f) -> f32 {
  let r = worlds.radius[cam.home];
  let d = length((site.xyz - cam.normal) * r + site.xyz * site.w - cam.normal * cam.height);
  let mu = dot(site.xyz, cam.sun);
  return smoothstep(6.0, 10.0, d) * (1.0 - smoothstep(0.48, 0.62, mu)) * smoothstep(-0.17, 0.0, mu);
}
fn sun_probe(pid: u32, i: u32) -> vec4f {
  let site = skyline_site(pid, i / 4u);
  if (sun_weight(site) == 0.0) { return vec4f(0.0); }
  let r = worlds.radius[cam.home];
  let p = site.xyz * (r + site.w) + cam.sun * SUN_STEPS[i % 4u];
  return vec4f(normalize(p), length(p) - r);
}
@compute @workgroup_size(128)
fn cast_horizons(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) k: u32) {
  let pid = group.x;
  if (k == 0u) {
    var need = tile_output[4096u + pid * 49u];
    if (need != 0u) {
      let b = terrain[patches.slot[pid]].bounds;
      let r = worlds.radius[cam.home];
      let n = normalize(b.xyz);
      let p = (n - cam.normal) * r - cam.normal * cam.height + n * (length(b.xyz) - r) * (1.0 - cam.orbit_lod);
      if (length(p) + patches.span[pid] * 0.96 + b.w <= 6.0) { need = 2u; }
    }
    sun_receiver = need;
  }
  let state = workgroupUniformLoad(&sun_receiver);
  if (state == 0u) { return; }
  if (state == 2u) { if (k < 49u) { tile_output[4096u + pid * 49u + k] = bitcast<u32>(1.0); } return; }
  for (var i = k; i < 196u; i += 128u) {
    let ray = sun_probe(pid, i);
    sun_gaps[i] = 1.0;
    if (any(ray.xyz != vec3f(0.0))) {
      let h = surface_height(u32(cam.home), ray.xyz);
      let cone = 0.028 + 0.072 * SUN_STEPS[i % 4u];
      sun_gaps[i] = smoothstep(-cone, cone, ray.w - h + 0.008);
    }
  }
  workgroupBarrier();
  if (k < 49u) {
    let s = k * 4u;
    let occ = min(min(sun_gaps[s], sun_gaps[s + 1u]), min(sun_gaps[s + 2u], sun_gaps[s + 3u]));
    tile_output[4096u + pid * 49u + k] = bitcast<u32>(mix(1.0, occ, sun_weight(skyline_site(pid, k)) * (1.0 - orbital_blend())));
  }
}
fn horizon_grid(pid: u32, xy: vec2u, step: u32, stride: u32, limit: u32) -> f32 {
  let cell = min(xy / step, vec2u(limit));
  let f = vec2f(xy - cell * step) / f32(step);
  let i = 4096u + pid * 49u + cell.x * stride + 7u * stride * cell.y;
  let v = bitcast<vec4f>(vec4u(tile_ids[i], tile_ids[i + stride], tile_ids[i + 7u * stride], tile_ids[i + 8u * stride]));
  return mix(mix(v.x, v.y, f.x), mix(v.z, v.w, f.x), f.y);
}
fn distant_visibility(vid: u32, pid: u32, distance: f32) -> f32 {
  if (distance <= 6.0 || cam.submerged >= 1.0 || cam.height >= 36.0) { return 1.0; }
  let xy = vec2u(vid % PATCH_COLS, vid / PATCH_COLS);
  let morph = patch_morph(terrain[patches.slot[pid]].samples[vid].point.xyz, worlds.radius[cam.home], patches.span[pid]);
  let fine = horizon_grid(pid, xy, PATCH_CELLS / 6u, 1u, 5u);
  return select(fine, mix(fine, horizon_grid(pid, xy, PATCH_CELLS / 3u, 2u, 2u), morph), morph > 0.0);
}
@vertex
fn vs_ground(@builtin(vertex_index) vid: u32, @builtin(instance_index) pid: u32) -> SurfaceVertex {
  var v = patch_sample(vid, tile_ids[pid], false);
  if (cam.height < 36.0) {
    let j = u32(cam.home);
    let n = normalize(v.radial);
    let deep_bed = worlds.ocean_flag[j] > 0.5 && worlds.lava_flag[j] < 0.5 && v.elevation < -0.05 && cam.submerged < 0.01;
    if (!deep_bed) {
      v.domain = sky_fill(j, n, v.elevation);
      if (worlds.ocean_flag[j] > 0.5 && worlds.lava_flag[j] < 0.5 && abs(v.elevation) < 0.04 && length(v.p) < 1.5) {
        let sea = surface_point(vec4f(n, 0.0), worlds.radius[j], true);
        v.lighting.x = dot(sea - v.p, n) + v.elevation;
      }
      if (worlds.lava_flag[j] > 0.5 && v.elevation < 0.34) {
        let downhill = v.normal.xyz - dot(n, v.normal.xyz) * n;
        let delta = downhill / max(length(downhill), 0.08);
        let origin = n * worlds.radius[j];
        let near = surface_height(j, normalize(origin + delta * 0.14));
        let outer = surface_height(j, normalize(origin + delta * 0.47));
        v.lighting.x = 1.0 - smoothstep(-0.06, 0.025, min(near, outer + 0.036));
      }
      let sol = solar(j, n, cam.sun);
      let sun_facing = dot(v.normal.xyz, cam.sun) > -0.15;
      v.lighting.y = select(0.0, sol * select(1.0, cloud_shadow(n * (worlds.radius[j] + max(0.0, v.elevation)), j), sun_facing), sol > 0.0);
      v.lighting.z = distant_visibility(vid, tile_ids[pid], length(v.p));
    }
  }
  return v;
}
fn land_coverage(altitude: f32, ocean: f32, footprint: f32) -> f32 {
  let aa = clamp(footprint * 0.19, 0.00025, 0.082);
  return mix(1.0, smoothstep(-aa, aa, altitude), ocean);
}
struct Region {
  color: vec3f, layers: vec4f, wet: f32, ore: f32, warp: vec3f, relief: vec3f, joints: vec3f, fracture: vec2f, melt: vec4f,
}
fn geology(p: vec3f, seed: f32, foot: f32) -> mat3x4f {
  let lod = log2(max(0.00001, foot) * f32(textureDimensions(cells).x));
  let province = textureSampleLevel(cells, wrap_smp, p * 0.025 + seed, lod - 5.32193);
  let strata = textureSampleLevel(cells, wrap_smp, (p * XYZ) * 0.25 + 0.73 * province.aar, lod - 2.0);
  var seam = vec4f(0.5);
  let seam_w = 1.0 - smoothstep(0.015, 0.023, foot);
  if (seam_w > 0.0) { seam = mix(vec4f(0.5), textureSampleLevel(cells, wrap_smp, p * 2.5 + 0.41 * strata.ara, lod + 2.32193), seam_w); }
  return mat3x4f(province, strata, seam);
}
// Unified basalt-plate & molten-channel lava model across all altitudes (0.01 km -> 2,000 km).
// Combines depth-weighted caldera pools with pinched tectonic fissures and a deep crimson-to-ember
// blackbody ramp (zero cellular SDF outlines, zero peach AgX clipping, zero LOD identity swap).
fn lava_crust(field: mat3x4f, h: f32, foot: f32) -> vec4f {
  let fold = field[0];
  let raft = field[1];
  let shards = field[2];
  let deep = smoothstep(-0.004, 0.14, -h);
  let aa_w = min(0.055, foot * 0.24);
  let seam = abs(raft.a - 0.5 + 0.34 * (fold.a - 0.5) + 0.16 * (shards.a - 0.5) + 0.022 * sin(cam.time * 0.28 + 4.0 * fold.r));
  let pinch = smoothstep(0.32, 0.78, fold.r);
  let rift = (1.0 - smoothstep(0.005, 0.036 + aa_w, seam)) * pinch;
  let pool = smoothstep(0.50, 0.84, 0.58 * fold.a + 0.42 * raft.a) * (0.28 + 0.72 * deep);
  let near_w = 1.0 - smoothstep(0.025, 0.18, foot);
  let crack = (1.0 - smoothstep(0.012, 0.11, shards.g)) * smoothstep(0.38, 0.72, raft.a) * near_w;
  let far_lava = smoothstep(0.04, 0.35, foot);
  let vein = saturate(max(pool * 0.86, rift * (0.88 - 0.32 * far_lava)) + 0.56 * crack);
  let hot = saturate(0.06 + 0.88 * vein + 0.16 * (shards.a - 0.5) * near_w);
  let orb_atten = mix(1.0, 0.44, far_lava);
  let glow = (vec3f(2.6, 0.11, 0.003) * hot * hot + vec3f(5.4, 1.48, 0.08) * pow(hot, 4.1)) * orb_atten;
  let crust_shade = vec3f(0.010, 0.007, 0.008) * (0.42 + 0.58 * mix(shards.r, fold.r, far_lava));
  let melt = crust_shade + glow * mix(0.62 + 1.05 * fold.a, 0.68, far_lava);
  let edge = h + 0.020 * smoothstep(0.32, 0.64, raft.a) + 0.009 * (shards.a - 0.5);
  let aa = 0.004 + min(0.04, foot);
  let shelf = smoothstep(-aa, aa, edge) * (1.0 - smoothstep(0.0, 0.015, h));
  let rim = vec3f(0.95, 0.11, 0.006) * exp(-72.0 * abs(edge)) * (0.06 + crack) * near_w;
  return vec4f(mix(melt, crust_shade + rim, shelf * near_w), mix(shelf, vein, far_lava));
}
fn regional(j: u32, n: vec3f, h: f32, slope: f32, cavity: f32, foot: f32) -> Region {
  let seed = rand_key(worlds.key[j], 103u);
  let p = n * (worlds.radius[j] + h);
  let skin = worlds.lava_flag[j] > 0.5;
  let field = geology(select(p, n * (worlds.radius[j] + max(0.0, h)), skin), seed, foot);
  let province = field[0];
  let strata = field[1];
  let seam = field[2];
  let deposits = 0.58 * (province.a - 0.5) + 0.31 * (strata.r - 0.5) + 0.21 * (seam.a - 0.5);
  let warp = 0.073 * (strata.ara - 0.5) + 0.007 * (seam.raa - 0.5);
  let fold = h + 0.28 * (province.r - 0.5) + 2.1 * warp.x + warp.y;
  let dip = AX + 0.58 * n;
  let joint_slope = dip * (seam.a - 0.5) + AZ * (strata.a - 0.5);
  let bands = fold * (26.0 + 18.0 * province.a) + 2.4 * (strata.r - 0.5) + 1.15 * sin(8.7 * fold + 5.2 * strata.a);
  // Filter each bedding wavelength separately as it drops below a pixel.
  let widths = foot * vec2f(35.0, 92.05);
  let band_pass = exp(-0.125 * widths * widths);
  let plate = 0.58 * sin(bands) * band_pass.x + 0.42 * sin(2.63 * bands + 6.1 * strata.a) * band_pass.y;
  let vein = smoothstep(0.56, 0.74, seam.a) * smoothstep(0.34, 0.69, strata.a);
  let high = smoothstep(-0.22, 1.45, h + 0.81 * deposits);
  let impact = worlds.morph_crater[j];
  let volcanic = saturate(worlds.morph_caldera[j] + worlds.lava_flag[j]);
  let bedding = saturate(worlds.morph_mesa[j] + 0.76 * worlds.morph_canyon[j] + 0.38 * worlds.morph_karst[j]);
  let ledges = smoothstep(0.23, 0.68, bedding * (0.57 + 1.93 * deposits + 0.27 * plate));
  let grade = saturate(1.0 - slope);
  let pigment = saturate(0.09 + 0.57 * high + 2.11 * deposits + 0.13 * cavity + impact * (0.39 * strata.a - 0.26));
  let base = mix(worlds.rock_lo[j], worlds.rock_hi[j], pigment);
  let veins = mix(base, mix(worlds.accent[j], base, impact), saturate(0.27 * vein + ledges * (0.12 + 0.11 * plate)));
  let basalt = mix(veins, vec3f(dot(veins, vec3f(0.28, 0.6, 0.12))), 0.18 + 0.5 * volcanic);
  // Truncated joint faces and resistant beds. Keep the bedding aligned
  // to elevation through steep cuts instead of stretching a top projection.
  let joint = saturate((seam.a - 0.49) * 4.7) * (0.53 + 0.47 * strata.a);
  let ledge = smoothstep(-0.32, 0.29, plate) - 0.5;
  let cut = max(volcanic, bedding) * smoothstep(0.04, 0.42, slope);
  let block = 0.17 - abs(seam.a - 0.49 + 0.24 * deposits);
  let rubble = max(0.0, block) * smoothstep(0.34, 0.66, strata.a);
  var fracture = vec2f(0.0);
  var relief = 0.0;
  var dust = 1.0;
  var melt = vec4f(0.0);
  if (skin) {
    if (h < 0.09) { melt = lava_crust(field, h, foot); }
    let column = mix(strata, seam, 0.58);
    let fault = seam.g + 0.16 * max(0.0, strata.a - 0.43);
    let exposed = smoothstep(0.47, 0.78, column.r + 0.53 * deposits);
    fracture = (1.0 - smoothstep(vec2f(0.014, 0.031), vec2f(0.096, 0.18), vec2f(fault))) * exposed;
    relief = 0.034 * min(column.r, 0.62) - 0.007 * fracture.y;
  }
  if (impact > 0.5) {
    // Local bowls and raised lips below the shared impact mesh resolution.
    for (var i = 0u; i < 2u; i++) {
      let scale = select(4.7, 12.4, i == 1u);
      let site = p * scale + seed;
      let id = vec3u(vec3i(floor(site)));
      let key = _hull_hash_u32(id.x ^ (id.y * 131u) ^ (id.z * 7717u));
      let offset = fract(site) - 0.5 + 0.19 * (vec3f(rand_key(key, 1u), rand_key(key, 2u), rand_key(key, 3u)) - 0.5);
      let radius = 0.13 + 0.20 * rand_key(key, 4u);
      let d = length(offset - n * dot(n, offset)) / radius + 0.17 * (seam.a - 0.5);
      let rim = smoothstep(0.48, 0.88, d) * (1.0 - smoothstep(0.88, 1.37, d));
      let bowl = 1.0 - smoothstep(0.04, 0.91, d);
      let fade = (1.0 - smoothstep(0.28, 0.4, length(offset))) * (1.0 - smoothstep(0.05, 0.23, foot * scale));
      relief += impact * (0.14 * rim - 0.36 * bowl) * fade * radius / scale;
      dust += fade * (0.1 * rim - 0.23 * bowl);
    }
  }
  let ribs = relief + 0.056 * (strata.a - 0.5) + 0.084 * (province.a - 0.5) + ledge * cut * 0.032;
  let detail = 0.007 * block + 0.026 * rubble + 0.012 * cut * ledge + relief;
  let face = 0.72 + 0.18 * ledge * cut + 0.52 * deposits + 0.19 * (seam.a - 0.42) - 0.23 * joint;
  let rock_joints = joint_slope * (0.42 + 0.48 * joint) + n * ((0.06 + 0.12 * bedding) * plate + 0.24 * (strata.a - 0.5) + 0.18 * (seam.a - 0.5));
  let rock = basalt * face * (1.0 - 0.71 * volcanic);
  let latitude = abs(dot(n, worlds.pole[j]));
  let polar = latitude * latitude * latitude * latitude;
  let temperature = worlds.surface_k[j];
  let water = worlds.ocean_flag[j] * (1.0 - worlds.lava_flag[j]);
  let air = smoothstep(0.003, 0.19, worlds.pressure_bar[j]);
  let dune = worlds.morph_mesa[j] * air;
  let wash = saturate(0.74 + 0.49 * (seam.a - 0.5) + 0.17 * sin(1.9 * cam.time + 6.1 * strata.r));
  let wet = water * smoothstep(0.0, 0.00027, h) * (1.0 - smoothstep(0.0003, 0.001 + 0.0015 * wash, h));
  let catchment = 1.0 - saturate(cavity);
  let fines = max(max(impact, dune) * smoothstep(0.38, 0.73, grade), smoothstep(0.64, 0.92, grade + 0.1 * catchment + 0.19 * deposits));
  let talus = mix(worlds.rock_hi[j], worlds.accent[j], 0.29 + 0.24 * strata.a) * (0.43 + 0.34 * dune);
  // Dark mare deposits collect on low floors. Ejecta on the uplifted
  // rim exposes brighter minerals, without sedimentary striping.
  let ejecta = smoothstep(-0.24, 0.51, h + 0.68 * deposits + 0.23 * (strata.a - 0.5));
  let regolith = mix(worlds.rock_lo[j], worlds.rock_hi[j], 0.24 + 0.45 * ejecta) * face * dust;
  let soil = mix(talus, regolith, impact);
  let forest = f32(worlds.has_land_life[j]) * smoothstep(0.5, 2.9, f32(worlds.life_tier[j]))
    * treeline(j, n, h) * smoothstep(-0.23, 0.12, deposits + 0.13 * catchment) * smoothstep(0.7, 0.94, grade) * saturate(cavity);
  let lichen = mix(worlds.flora_tint[j] * vec3f(0.51, 0.45, 0.21), soil, 0.58) * (0.18 + 0.44 * seam.a);
  let sand = mix(soil, lichen, forest);
  let cover = mix(rock, sand, fines * (1.0 - 0.87 * volcanic));
  // Wind-exposed ridges shed powder. Firn collects in shaded cirques.
  let snowline = max(-0.16, (temperature - 272.0) * 0.137 - 1.35 * polar);
  let frost = air * (1.0 - volcanic) * f32(worlds.liquid[j] != 3u);
  let macro_dep = 0.58 * (province.a - 0.5) + 0.31 * (strata.r - 0.5);
  let snow = frost * smoothstep(-0.14, 0.38, h - snowline + 0.22 * catchment + 0.85 * macro_dep)
    * smoothstep(0.62, 0.88, grade + 0.06 * (strata.a - 0.5));
  let ice = (1.0 - smoothstep(249.0, 281.0, temperature)) * (1.0 - smoothstep(0.1, 1.84, h));
  let glacial = mix(vec3f(0.14, 0.32, 0.48), worlds.air[j] * 0.58 + worlds.water_shallow[j] * 0.42, 0.62);
  let frost_white = mix(vec3f(0.74, 0.78, 0.82), worlds.air[j] * 0.3 + vec3f(0.62), 0.5);
  let pack = mix(frost_white, glacial, ice * (0.51 + 0.48 * strata.r));
  let dry = smoothstep(0.18, 0.36, latitude) * (1.0 - smoothstep(0.46, 0.64, latitude));
  let climate = air * water * smoothstep(249.0, 285.0, temperature);
  let moisture = smoothstep(-0.21, 0.09, deposits + 0.13 * catchment - 0.20 * dry);
  let woodland = f32(worlds.has_land_life[j]) * moisture * climate * treeline(j, n, h) * smoothstep(0.48, 0.92, grade);
  let canopy = mix(worlds.flora_tint[j] * 0.28, worlds.flora_tint[j] * 0.13, moisture);
  let arid_soil = mix(worlds.rock_hi[j], worlds.accent[j], 0.52) * 0.82;
  let belt = mix(mix(cover, arid_soil, dry * climate * fines * 0.82), canopy, woodland);
  let cap = climate * smoothstep(0.68, 0.9, latitude + 0.11 * h + 0.19 * deposits);
  let peaks = climate * smoothstep(1.12, 1.95, h + 0.57 * polar + 0.49 * deposits) * smoothstep(0.31, 0.77, grade);
  let slate = mix(belt, vec3f(0.074, 0.089, 0.098), frost * (1.0 - smoothstep(0.53, 0.82, grade)) * max(climate, worlds.morph_ridge[j]));
  // Use continuous strata here. Damp high-frequency speckle across snowfields.
  let snow_cover = max(peaks, max(cap, snow));
  let joints = rock_joints * (1.0 - 0.80 * snow_cover);
  let facets = (0.44 * (seam.a - 0.5) + 0.34 * (strata.a - 0.5) + 0.07 * bedding * plate) * (1.0 - 0.72 * snow_cover);
  let basin_var = (0.18 * (province.a - 0.5) + 0.14 * (strata.r - 0.5)) * (1.0 - snow_cover * 0.5);
  let scour = smoothstep(0.06, 0.46, slope + 0.14 * (0.5 - strata.a));
  let color = mix(slate, pack, snow_cover) * (1.0 + basin_var + scour * facets);
  let loose = fines * (1.0 - 0.74 * volcanic);
  // Snow covers soil and bedrock. Neither parent can contribute an
  // unrelated layer at the midpoint of a blend.
  let bare = (1.0 - loose) * (1.0 - snow);
  let layers = vec4f(bare * (1.0 - ledges), bare * ledges, loose * (1.0 - snow), snow);
  let rugged = (0.83 * bare + 0.08 * snow_cover + 0.82 * impact + 0.31 * loose) * (1.0 - 0.72 * snow_cover) * (1.0 - dune * fines);
  return Region(color, layers, wet, deposits, warp, vec3f(detail, ribs, rugged), joints, fracture, melt);
}
struct Mineral {
  color: vec3f,
  rough: f32,
  grad: vec3f,
  ao: f32,
}
// Hexagonal lattice with per-vertex rotation/shift for non-repeating PBR.
fn hex_sample(uv: vec2f, lod: f32, layers: vec4f, mask: u32, mean: vec4f) -> mat2x4f {
  let q = uv + 0.11 * sin(uv.yx * 2.71 + sin(uv * 1.63));
  let grid = vec2f(q.x - 0.57735027 * q.y, 1.15470054 * q.y) * 1.96;
  let cell_id = floor(grid);
  let f = fract(grid);
  let corner = f.x + f.y > 1.0;
  let a = select(f, 1.0 - f, corner);
  let b = vec3f(1.0 - a.x - a.y, a);
  let b_min = min(b.x, min(b.y, b.z));
  let bw = max(vec3f(0.0), b - b_min);
  let w = bw * bw * bw;
  let weights = w / max(1e-6, dot(w, vec3f(1.0)));
  var color = vec4f(0.0);
  var relief = vec4f(0.0);
  for (var i = 0u; i < 3u; i++) {
    if (weights[i] == 0.0) { continue; }
    let d = vec2f(f32(i == 1u), f32(i == 2u));
    let vertex = vec2i(cell_id + select(d, 1.0 - d, corner));
    let key = _hull_hash_u32((u32(vertex.x) * 73856093u) ^ (u32(vertex.y) * 19349663u));
    let angle = (f32(key & 255u) - 127.5) * 0.001;
    let shift = vec2f(f32((key >> 8u) & 4095u), f32(key >> 20u)) / 4096.0;
    let rot = mat2x2f(cos(angle), sin(angle), -sin(angle), cos(angle));
    let p = rot * uv + shift;
    var pigment = vec4f(0.0);
    var face = vec4f(0.0);
    for (var active_layers = mask; active_layers != 0u; active_layers &= active_layers - 1u) {
      let k = firstTrailingBit(active_layers);
      pigment += textureSampleLevel(pbr_albedo_rough, wrap_smp, p, k, lod) * layers[k];
      face += textureSampleLevel(pbr_normal_ao, wrap_smp, p, k, lod) * layers[k];
    }
    let normal = 2.0 * face.xyz - 1.0;
    color += pigment * weights[i];
    relief += vec4f(normal.xy * rot / max(0.33, normal.z), 1.0, face.w) * weights[i];
  }
  // Restore variance in linear colour, cavity visibility and tangent slopes.
  let inv = inverseSqrt(dot(weights, weights));
  return mat2x4f(vec4f((color.rgb - mean.rgb) * inv, color.a), vec4f(relief.xy * inv, 1.0, (relief.a - mean.a) * inv));
}
fn mineral(p: vec3f, wn: vec3f, lod: f32, layers: vec4f) -> Mineral {
  // Prune minor layers smoothly while preserving at least the dominant layer
  // and full 2-layer crossfades across geological boundaries.
  let top = max(max(layers.x, layers.y), max(layers.z, layers.w));
  let floor_w = min(top - 0.001, max(0.31, top * 0.55));
  let contributing = max(layers - floor_w, vec4f(0.0));
  let mix_layers = contributing / dot(contributing, vec4f(1.0));
  let bits = select(vec4u(0), vec4u(1, 2, 4, 8), contributing > vec4f(0.0));
  let mask = bits.x | bits.y | bits.z | bits.w;
  let mip = textureNumLevels(pbr_albedo_rough) - 1u;
  var mean = vec4f(0.0);
  for (var remaining = mask; remaining != 0u; remaining &= remaining - 1u) {
    let k = firstTrailingBit(remaining);
    mean += mix_layers[k] * vec4f(textureLoad(pbr_albedo_rough, vec2i(0), k, mip).rgb, textureLoad(pbr_normal_ao, vec2i(0), k, mip).w);
  }
  let m = abs(wn * XYZ);
  let peak = max(m.x, max(m.y, m.z));
  let low = max(peak - 0.05, min(m.x, min(m.y, m.z)));
  let w = smoothstep(vec3f(low), vec3f(max(peak, low + 1e-6)), m);
  let weights = select(w, vec3f(1, 0, 0), peak == low) / dot(select(w, vec3f(1, 0, 0), peak == low), vec3f(1.0));
  let oct = clamp(lod - 1.25, 0.0, 2.0);
  let q = (p * XYZ) * (32.0 * exp2(-floor(oct)));
  let f = smoothstep(0.36, 0.64, fract(oct));
  let bands = vec2f(1.0 - f, f);
  var color = vec4f(0.0); var grad = vec3f(0.0); var ao = 0.0;
  for (var i = 0u; i < 3u; i++) {
    if (weights[i] == 0.0) { continue; }
    let u = (i + 1u) % 3u;
    let v = (i + 2u) % 3u;
    let uv = vec2f(q[u], q[v]);
    for (var b = 0u; b < 2u; b++) {
      if (bands[b] == 0.0) { continue; }
      let weight = weights[i] * bands[b];
      let layer = hex_sample(uv * select(1.0, 0.5, b == 1u), lod - floor(oct) - f32(b), mix_layers, mask, mean);
      color += layer[0] * weight;
      grad += (XYZ[u] * layer[1].x + XYZ[v] * layer[1].y) * weight;
      ao += layer[1].w * weight;
    }
  }
  // Keep contrast constant through the centre of each crossfade.
  let gain = inverseSqrt(dot(weights, weights) * dot(bands, bands));
  return Mineral(saturate(mean.rgb + gain * color.rgb), color.a, gain * (grad - wn * dot(grad, wn)), saturate(mean.a + gain * ao));
}
struct Pbr {
  albedo: vec3f,
  normal: vec3f,
  rough: f32,
  metal: f32,
  visibility: f32,
}
// GGX (Trowbridge-Reitz), height-correlated Smith and Schlick. The
// integrated split-sum GGX fit estimates the directional single-scatter
// albedo E for a white mirror. Return the missing (1-E) to the same
// lobe, weighted by the Fresnel reflectance of the next bounce.
fn ggx(m: Pbr, v: vec3f, l: vec3f) -> vec3f {
  let n = m.normal;
  let nl = saturate(dot(n, l));
  let nv = dot(n, v);
  if (nv <= 0.0 || nl <= 0.0) { return vec3f(0.0); }
  let h = normalize(v + l);
  let nh = saturate(dot(n, h));
  let a = m.rough * m.rough;
  let a2 = a * a;
  let denom = nh * nh * (a2 - 1.0) + 1.0;
  let d = a2 / (3.14159265 * denom * denom);
  let gv = nl * sqrt(nv * nv * (1.0 - a2) + a2);
  let gl = nv * sqrt(nl * nl * (1.0 - a2) + a2);
  let smith = 0.5 / max(1e-5, gv + gl);
  let f0 = mix(vec3f(0.04), m.albedo, m.metal);
  let fresnel = f0 + (1.0 - f0) * pow(1.0 - saturate(dot(h, v)), 5.0);
  // Fit 1-E to the split-sum integral of correlated Smith GGX over
  // visible directions, with x resolving grazing angles at low alpha.
  // At alpha=1 the exact loss is nv * log(1+1/nv).
  let x = nv / (nv + a);
  let y = 1.0 - x;
  let edge = nv * log(1.0 + 1.0 / nv);
  let loss = x * (y * (0.191 + 1.435 * x * y + a * (0.758 - 1.980 * a)) + a * (1.404 * a - 1.516))
    + edge * a * (1.519 - 0.164 * a);
  let energy = 1.0 - clamp(loss, 0.0, 0.7);
  let compensated = 1.0 + f0 * (1.0 / energy - 1.0);
  let spec = d * smith * fresnel * compensated;
  let diffuse = m.albedo * ((1.0 - m.metal) / 3.14159265) * (1.0 - fresnel);
  return nl * (diffuse + spec) * smoothstep(0.0, 0.085, nv);
}
fn ground_light(j: u32, n: vec3f, h: f32, v: vec3f, m: Pbr, shadow: f32, sss: vec3f, sky: vec3f) -> vec3f {
  let sun = star_direction(j, n, h, 0u);
  var direct = vec3f(0.0);
  var c = vec3f(0.0);
  for (var k = 0u; k < u32(system_state.star_count); k++) {
    let l = star_direction(j, n, h, k);
    if (k > 0u && dot(n, l) < -0.08) { continue; }
    let energy = 4.6 * irradiance(j, k) * beam(j, n, l, h);
    var visibility = shadow;
    if (k == 0u) { direct = energy; }
    else {
      // Nearly coincident suns share the same silhouette and overcast.
      visibility = mix(solar(j, n, l), shadow, smoothstep(0.969, 0.9997, dot(sun, l)));
    }
    let wrap = pow(saturate(dot(-l, v)), 3.0);
    var reflected = ggx(m, v, l);
    if (worlds.climate[j] == 5u) {
      let mu = dot(m.normal, l);
      let term = smoothstep(-0.04, 0.08, dot(n, l));
      let incidence = 0.5 * (mu + sqrt(mu * mu + 0.02));
      let scatter = incidence / max(0.34, incidence + saturate(dot(m.normal, v)));
      reflected = m.albedo * scatter * (0.32 + 0.17 * saturate(dot(v, l))) * term;
    }
    c += energy * (reflected + sss * wrap) * visibility;
  }
  let hemi = saturate(0.5 + 0.5 * dot(n, m.normal));
  let rock = mix(worlds.rock_lo[j], worlds.rock_hi[j], 0.35);
  let orbit_night = mix(1.0, smoothstep(-0.34, 0.08, dot(n, sun)), smoothstep(24.0, 80.0, cam.height));
  let sky_floor = select(vec3f(0.028, 0.032, 0.042), mix(vec3f(0.052, 0.068, 0.095), worlds.air[j] * 0.22, 0.45), has_air(j)) * orbit_night;
  let sky_ibl = max(sky, sky_floor);
  let bounce = rock * (sky_ibl * 1.15 + direct * (0.31831 * max(0.0, dot(n, sun))));
  let sea_bounce = worlds.water_shallow[j] * (worlds.ocean_flag[j] * exp(-max(0.0, h) * 1.4) * (0.09 + 0.16 * (1.0 - hemi)) * (0.32 + 0.32 * length(direct)));
  var aurora_fill = vec3f(0.0);
  if (worlds.aurora_strength[j] > 0.01 && cam.height < 72.0) {
    let night_aur = 1.0 - smoothstep(-0.18, 0.22, dot(n, sun));
    let aur_pal = aurora_palette(j);
    aurora_fill = worlds.aurora_strength[j] * night_aur * (aur_pal[0] * 0.18 + aur_pal[1] * 0.08) * (0.04 + 0.22 * hemi * hemi) * (1.0 - smoothstep(24.0, 70.0, cam.height));
  }
  let rings = worlds.ring_tint[j] * (0.026 * worlds.density[j]);
  let parent_light = planetshine(j, m.normal, sun);
  let diffuse = mix(parent_light, vec3f(dot(parent_light, vec3f(0.3, 0.6, 0.1))) + 0.024, worlds.morph_crater[j]);
  let fill = mix(bounce, sky_ibl * 1.35, hemi) + sea_bounce + aurora_fill + diffuse + rings;
  let f0 = mix(vec3f(0.04), m.albedo, m.metal);
  let min_albedo = select(0.042, 0.005, worlds.lava_flag[j] > 0.5);
  let ambient = (1.0 - f0) * (1.0 - m.metal) * max(m.albedo, vec3f(min_albedo)) + f0 * (1.0 - 0.48 * m.rough);
  return c + max(0.21, m.visibility) * ambient * fill;
}
fn ocean_color(j: u32, depth: f32, ore: f32) -> vec3f {
  let shelf = exp(-max(0.0, depth) * 12.0 / max(0.01, worlds.clarity[j]));
  return mix(worlds.water_deep[j], worlds.water_shallow[j], 0.54 * shelf * shelf) * (0.74 + 0.68 * ore);
}
fn finish_mineral(j: u32, geo: Region, normal: vec3f, albedo: vec3f, rough: f32, ao: f32, h: f32, shore: f32) -> Pbr {
  let exposed = geo.layers.x + geo.layers.y;
  let metal = worlds.metallic[j] * exposed * (1.0 - geo.wet) * (1.0 - shore);
  let wet_albedo = albedo * (1.0 - 0.52 * geo.wet);
  var color = mix(wet_albedo, ocean_color(j, -h, geo.ore), shore);
  if (shore > 0.0 && (worlds.liquid[j] == 1u || worlds.liquid[j] == 2u)) {
    let shelf = exp(5.6 * min(h, 0.0));
    let sea = mix(worlds.water_deep[j] * 0.49, worlds.water_shallow[j] * 0.88, shelf);
    let ice = smoothstep(0.69, 0.86, abs(dot(worlds.pole[j], normal)) + 0.12 * geo.ore);
    let sea_ice = mix(vec3f(0.72, 0.78, 0.84), worlds.air[j] * 0.32 + vec3f(0.60), 0.5);
    color = mix(wet_albedo, mix(sea, sea_ice, ice), shore);
  }
  if (worlds.lava_flag[j] > 0.5) { return Pbr(albedo * 0.14, normal, max(0.88, rough), metal * 0.35, ao); }
  let dust = worlds.morph_crater[j] * geo.layers.z;
  let dry = clamp(rough, 0.78 + 0.16 * dust, 0.92 + 0.06 * dust);
  let gloss = mix(mix(dry, 0.25 + 0.2 * saturate(geo.ore + 0.5), geo.wet), 0.39, shore);
  let dust_cover = smoothstep(0.57, 1.0, worlds.morph_crater[j]) * (1.0 - shore);
  return Pbr(color, normal, mix(gloss, 0.99, dust_cover), metal * (1.0 - dust_cover), ao);
}
fn orbital_normal(j: u32, n: vec3f, h: f32, foot: f32) -> vec3f {
  let r = worlds.radius[j];
  let axis = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.99);
  let t1 = normalize(cross(axis, n));
  let t2 = cross(n, t1);
  let d = clamp(foot * 0.95, 0.14, 1.8) / r;
  let n1 = normalize(n + t1 * d);
  let n2 = normalize(n + t2 * d);
  let p0 = n * (r + h);
  let dp1 = n1 * (r + surface_height(j, n1)) - p0;
  let dp2 = n2 * (r + surface_height(j, n2)) - p0;
  let face = cross(dp1, dp2);
  return normalize(select(-face, face, dot(n, face) > 0.0) + n * 1e-9);
}
fn orbital(j: u32, n: vec3f, wn: vec3f, ray: vec3f, h: f32, foot: f32) -> vec3f {
  let land = land_coverage(h, worlds.ocean_flag[j], foot * (1.0 + 2.4 * worlds.lava_flag[j]));
  let relief = land * (1.0 - smoothstep(0.45, 1.85, foot));
  let normal = normalize(mix(n, wn, relief));
  let mat_slope = (1.0 - saturate(dot(n, normal))) * (1.0 - 0.55 * smoothstep(0.25, 1.2, foot));
  let geo = regional(j, n, h, mat_slope, 1.0, foot);
  let m = finish_mineral(j, geo, normal, geo.color, worlds.roughness[j], 1.0, h, 1.0 - land);
  let sun = select(normalize(-worlds.pos[j] - n * worlds.radius[j]), cam.sun, j == u32(cam.home));
  var shadow = solar(j, n, sun);
  if (j == u32(cam.home)) { shadow *= cloud_shadow(n * (worlds.radius[j] + max(0.0, h)), j); }
  let c = ground_light(j, n, max(0.0, h), -ray, m, shadow, vec3f(0.0), sky_fill(j, n, h));
  if (worlds.lava_flag[j] <= 0.5) { return c; }
  // Match surface_material() at far=1 so the 36 km pipeline switch is 100% continuous.
  return mix(c, geo.melt.rgb, 1.0 - land);
}
@fragment
fn fs_elevation(in: SurfaceVertex) -> @location(0) vec4f {
  let h = surface_height(u32(cam.home), normalize(in.radial));
  return vec4f(h, step(0.0, h), length(in.p), 1.0);
}
override ground_lod: u32 = 0u;
fn surface_material(in: SurfaceVertex, j: u32, n: vec3f, ray: vec3f, dist: f32, immersed: f32) -> vec3f {
  let h = in.elevation;
  let r = worlds.radius[j];
  let p = n * (r + h);
  let wn = normalize(in.normal.xyz);
  let footprint = 2.0 * dist / (cam.focal * cam.view_h);
  let dx = dpdx(in.p);
  let dy = dpdy(in.p);
  let foot = clamp(max(length(dx), length(dy)), footprint, 4.0 * footprint);
  let frequency = length(fwidth(n)) * r;
  let coast_aa = fwidth(h);
  let far = select(0.0, orbital_blend(), ground_lod == 1u);
  let land = land_coverage(h, worlds.ocean_flag[j], frequency * (1.0 + 2.4 * worlds.lava_flag[j]));
  let lava = worlds.lava_flag[j];
  let ocean = worlds.ocean_flag[j] * (1.0 - lava);
  let depth = max(0.0, -h) * ocean;
  let mean_bed = ocean_color(j, depth, 0.0) * (0.12 + 0.78 * smoothstep(-0.09, 0.33, dot(n, cam.sun)));
  // Only submerged or orbital rays need the detailed bed under opaque water.
  let buried = smoothstep(0.0025, 0.006 + min(0.018, coast_aa), depth);
  let abyss = max(buried, smoothstep(0.046, 0.13, depth / worlds.clarity[j])) * (1.0 - immersed);
  let land_relief = land * (1.0 - smoothstep(0.43, 2.7, frequency));
  let surface = normalize(mix(n, mix(wn, normalize(wn), far), mix(1.0, land_relief, far)));
  let slope = 1.0 - saturate(dot(n, surface)) * mix(min(1.0, length(in.normal.xyz)), 1.0, far);
  let cavity = mix(in.normal.w, 1.0, far);
  let hidden = far <= 0.0 && (abyss >= 1.0 || (lava > 0.5 && h < -0.012));
  var geo = Region();
  if (!hidden) { geo = regional(j, n, h, slope, cavity, mix(foot, frequency, far)); }
  // Differentiate the joint and outcrop heights before blending their
  // slopes. A change in footprint or snow cover is not a height step.
  let ribs = footprint / (footprint + 0.012);
  let cliff = smoothstep(0.12, 0.55, slope);
  let weights = vec2f(1.0 - ribs, ribs) * (geo.relief.z * (1.0 - 0.52 * cliff));
  // Use the interpolated slope for octave choice. Triangle derivatives
  // would put a different texture scale on each face of a coarse patch.
  let atlas_foot = footprint * inverseSqrt(max(0.125, abs(dot(wn, ray))));
  let relief = vec2f(dot(dpdx(geo.relief.xy), weights), dot(dpdy(geo.relief.xy), weights));
  if (hidden) { return select(mean_bed, vec3f(0.38, 0.056, 0.008), lava > 0.5); }
  let tangent = cross(dy, surface);
  let area = dot(dx, tangent);
  let gradient = tangent * relief.x + cross(surface, dx) * relief.y;
  let graze = smoothstep(0.06, 0.28, saturate(dot(surface, -ray)));
  let fine = 1.0 - far;
  let gain = fine * graze / (1.0 + 5.5 * atlas_foot);
  let limit = mix(2.6 + 1.4 * lava, 2.0, worlds.morph_crater[j]);
  let outcrop = -sign(area) * gradient * (gain / max(1e-11, abs(area) + limit * length(gradient)));
  let planes = geo.joints - surface * dot(geo.joints, surface);
  var albedo = geo.color;
  // Apply macro geological strata, rock fractures, and outcrop relief across the
  // entire 0..36 km surface regime (zero extra texture taps, kills melted-clay blur).
  let macro_n = normalize(surface + outcrop + planes * (0.28 + 0.72 * cliff) * gain);
  var normal = normalize(macro_n - ray * fine * max(0.0, dot(macro_n, ray) + 0.064));
  var rough = worlds.roughness[j];
  var ao = saturate(cavity);
  let detail_fade = fine * (1.0 - abyss) * (1.0 - smoothstep(0.0025, 0.016, atlas_foot));
  if (detail_fade > 0.0) {
    let lod = log2(max(0.00001, atlas_foot) * 8192.0);
    let detail = mineral(p + geo.warp, wn, lod, geo.layers);
    let sand_filter = worlds.morph_mesa[j] * geo.layers.z;
    let filtered = 1.0 - sand_filter * smoothstep(0.0, 0.00067, foot);
    let strength = detail_fade * graze * filtered * (0.72 + 0.34 * cliff + 0.22 * lava);
    let perturbed = normalize(macro_n + detail.grad * strength);
    normal = normalize(perturbed - ray * detail_fade * max(0.0, dot(perturbed, ray) + 0.064));
    let detail_ao = mix(0.32 + 0.76 * detail.ao, 0.84 + 0.18 * detail.ao, geo.layers.w);
    let tint = mix(geo.color, detail.color, 0.36 * (1.0 - 0.50 * geo.layers.w)) * detail_ao;
    albedo = mix(geo.color, tint, detail_fade * filtered * (1.0 - 0.82 * worlds.morph_crater[j]));
    rough = mix(rough, detail.rough, detail_fade);
    ao *= mix(1.0, mix(detail.ao, 1.0, 0.65 * geo.layers.w), detail_fade);
  }
  albedo *= clamp(0.62 + 0.38 * cavity, 0.64, 1.12);
  let frost = geo.layers.w;
  let shore = far * (1.0 - land);
  let m = finish_mineral(j, geo, normal, albedo, rough, ao, h, shore);
  let occlusion = select(in.lighting.z, visibility(in.p, wn, in.clip.xy, in.lighting.z), in.lighting.y > 0.001 || far > 0.0);
  // Match the displaced receiver. The bed rises to sea level as its
  // orbital liquid replaces the separate wave mesh.
  let receiver = n * (r + mix(h, max(0.0, h), far));
  var sky = in.domain;
  var transmission = in.lighting.y;
  if (far > 0.0) {
    if (has_air(j)) { sky = mix(sky, diffuse_column(j, n, max(0.0, h)), far); }
    transmission = mix(transmission, solar(j, n, cam.sun) * cloud_shadow(receiver, j), far);
  }
  let shadow = transmission * occlusion * mix(smoothstep(0.0, 0.12, dot(wn, cam.sun)), 1.0, far);
  let daylight_fill = smoothstep(-0.07, 0.39, dot(n, cam.sun));
  sky = mix(sky, vec3f(dot(sky, vec3f(0.24, 0.58, 0.18))), 0.62 * smoothstep(6.0, 18.0, cam.height) * (1.0 - far));
  sky += daylight_fill * (1.0 - far) * (1.0 - shadow * saturate(dot(normal, cam.sun))) * vec3f(0.108, 0.129, 0.114)
    * f32(has_air(j)) * (1.0 - lava);
  sky += (1.0 - far) * frost * mix(vec3f(0.08, 0.11, 0.14), worlds.air[j] * 0.24, 0.55) * smoothstep(-0.18, 0.14, dot(n, cam.sun));
  let sand = geo.layers.z * worlds.morph_mesa[j];
  let frost_sss = mix(vec3f(0.012, 0.048, 0.078), worlds.air[j] * 0.085, 0.5);
  let dune_sss = mix(vec3f(0.066, 0.022, 0.003), worlds.accent[j] * 0.09, 0.65);
  let sss = (frost_sss * frost + dune_sss * sand) * (1.0 - 0.4 * slope);
  let swash_zone = ocean > 0.0 && abs(h) < 0.015 && foot < 0.003 && immersed < 1.0;
  let submerged = depth > 0.0 && far < 1.0 && abyss < 1.0;
  var sunlight = vec3f(0.0);
  if (swash_zone || submerged) { sunlight = daylight(j) * beam(j, n, cam.sun, 0.0); }
  var seafloor = mean_bed;
  if (submerged) {
    let sun = transmitted_sun(n);
    let exit = p + sun * (depth / max(0.2, dot(n, sun)));
    let caustics = caustic_light(exit, depth, foot);
    let lit = saturate(dot(normal, sun)) * shadow;
    let beam_water = exp(-depth / worlds.clarity[j] * vec3f(5.2, 3.2, 2.7));
    let bed = mix(albedo, worlds.accent[j] * 0.67, 0.72 * geo.layers.z);
    let light = sunlight * (2.6 * system_state.power) * (0.47 + 2.1 * caustics) * lit * beam_water;
    let bottom = bed * (sky + light) * mix(ao, 1.0, 0.6 * geo.layers.z);
    seafloor = mix(bottom, mean_bed, abyss);
  }
  let flooded = smoothstep(0.0, 0.005, depth) * (1.0 - far);
  var c = seafloor;
  if (flooded < 1.0) {
    let exposed = ground_light(j, n, max(0.0, h), -ray, m, shadow, sss * (1.0 - far), sky);
    let opposition = pow(saturate(dot(-ray, cam.sun)), 9.0);
    let grain = vec3u(vec3i(floor(p * 730.0)));
    let glint = frost * (1.0 - far) * (1.0 - smoothstep(0.00025, 0.001, foot)) * smoothstep(0.995, 1.0, rand_key(grain.x ^ (grain.y * 919u), grain.z));
    c = mix(exposed * (1.0 + 0.54 * opposition * worlds.morph_crater[j] * (1.0 - far)) + glint * shadow * 0.27, seafloor, flooded);
  }
  if (swash_zone) {
    let level = in.lighting.x - h;
    let methane = worlds.liquid[j] == 3u;
    let bubbles = breaker(n * r, level, 0.0, foot, coast_aa);
    let swash = smoothstep(0.51, 0.91, dot(n, wn)) * select(0.79, 0.35, methane) * (1.0 - immersed) * (1.0 - smoothstep(0.001, 0.003, foot));
    let top = smoothstep(-0.07, 0.18, dot(n, cam.sun));
    let sun = sunlight * shadow * top;
    c = mix(c, froth(methane, top, sun), saturate(bubbles * swash));
  }
  if (worlds.biolum_strength[j] > 0.0) {
    let night = 1.0 - smoothstep(-0.14, 0.06, dot(n, cam.sun));
    let spores = night * treeline(j, n, h) * smoothstep(0.047, 0.25, geo.ore) * geo.layers.z;
    c += worlds.biolum[j] * worlds.biolum_strength[j] * spores * (0.13 - 0.11 * shadow) * (1.0 - far);
  }
  if (lava > 0.0) {
    let crack = geo.fracture.x * (1.0 - smoothstep(0.002, 0.018, h)) * saturate(in.lighting.x);
    c *= 1.0 - 0.68 * geo.fracture.y * fine;
    let bank = (0.34 + 0.66 * saturate(in.lighting.x)) * exp(-max(h, 0.0) * 6.5) * (1.0 - smoothstep(0.38, 0.78, h));
    let overhang = saturate(0.75 - 0.85 * dot(normal, n) + 0.95 * dot(wn - normal, n));
    c += vec3f(1.85, 0.24, 0.018) * bank * (0.08 + 0.92 * sqrt(slope)) * overhang * (0.18 + 0.82 * ao * ao) * (1.0 - 0.70 * geo.fracture.y) * (1.0 - far);
    c += vec3f(5.2, 0.58, 0.011) * crack * (0.58 * bank) * fine;
    c = mix(c, geo.melt.rgb, mix(geo.melt.a, 1.0 - land, far));
  }
  return c;
}
@fragment
fn fs_orbit_ground(in: SurfaceVertex) -> @location(0) vec4f {
  let j = u32(cam.home);
  let n = normalize(in.radial);
  let ray = normalize(in.p);
  let r = worlds.radius[j];
  let dnx = dpdx(n);
  let dny = dpdy(n);
  let foot = length(abs(dnx) + abs(dny)) * r;
  let blend = smoothstep(36.0, 72.0, cam.height);
  var h = in.elevation;
  var wn = normalize(in.normal.xyz);
  if (blend > 0.0) {
    let view = vec2f(cam.aspect, 1.0) * cam.view_h;
    let uv = in.clip.xy / view;
    let texel = 1.0 / vec2f(textureDimensions(mirror_map));
    let site = textureSampleLevel(mirror_map, linear_smp, uv, 0.0);
    let coast = worlds.ocean_flag[j] > 0.5 && ((site.g > 0.0 && site.g < 1.0) || (worlds.lava_flag[j] > 0.5 && site.r < 0.16));
    var h_orb = site.r;
    if (site.a < 0.999 || coast) { h_orb = surface_height(j, n); }
    let sL = textureSampleLevel(mirror_map, linear_smp, uv - vec2f(texel.x, 0.0), 0.0);
    let sR = textureSampleLevel(mirror_map, linear_smp, uv + vec2f(texel.x, 0.0), 0.0);
    let sD = textureSampleLevel(mirror_map, linear_smp, uv - vec2f(0.0, texel.y), 0.0);
    let sU = textureSampleLevel(mirror_map, linear_smp, uv + vec2f(0.0, texel.y), 0.0);
    var wn_orb = wn;
    if (site.a >= 0.999 && sL.a >= 0.999 && sR.a >= 0.999 && sD.a >= 0.999 && sU.a >= 0.999) {
      let scale = view * texel;
      let sx = dnx * (2.0 * r * scale.x);
      let sy = dny * (2.0 * r * scale.y);
      let d_scale = max(0.35, 0.5 * (length(sx) + length(sy)));
      let dx_l = site.r - sL.r; let dz_l = (site.b - sL.b) / d_scale;
      let dx_r = sR.r - site.r; let dz_r = (sR.b - site.b) / d_scale;
      let wl = 1.0 / (0.04 + dx_l * dx_l + dz_l * dz_l * 4.0);
      let wr = 1.0 / (0.04 + dx_r * dx_r + dz_r * dz_r * 4.0);
      let dhx = clamp(2.0 * (wl * dx_l + wr * dx_r) / (wl + wr), -1.1 * length(sx), 1.1 * length(sx));
      let dy_d = site.r - sD.r; let dz_d = (site.b - sD.b) / d_scale;
      let dy_u = sU.r - site.r; let dz_u = (sU.b - site.b) / d_scale;
      let wd = 1.0 / (0.04 + dy_d * dy_d + dz_d * dz_d * 4.0);
      let wu = 1.0 / (0.04 + dy_u * dy_u + dz_u * dz_u * 4.0);
      let dhy = clamp(2.0 * (wd * dy_d + wu * dy_u) / (wd + wu), -1.1 * length(sy), 1.1 * length(sy));
      let face = cross(sy + n * dhy, sx + n * dhx);
      let occ = smoothstep(0.55, 1.6, max(min(abs(dz_l), abs(dz_r)), min(abs(dz_d), abs(dz_u))));
      wn_orb = normalize(mix(normalize(select(-face, face, dot(n, face) > 0.0) + n * 1e-9), wn, occ));
    }
    h = mix(h, h_orb, blend);
    wn = normalize(mix(wn, wn_orb, blend));
  }
  return vec4f(aerial_air(orbital(j, n, wn, ray, h, foot), ray, length(in.p)), 1.0);
}
@fragment
fn fs_ground(in: SurfaceVertex) -> @location(0) vec4f {
  let j = u32(cam.home);
  let n = normalize(in.radial);
  let ray = normalize(in.p);
  let dist = length(in.p);
  let immersed = immersion(ray);
  let color = surface_material(in, j, n, ray, dist, immersed);
  var seen = vec3f(0.0);
  if (immersed < 1.0) { seen = aerial_air(color, ray, dist); }
  if (immersed > 0.0) {
    let horizon = smoothstep(-0.095, 0.0, dot(ray, cam.normal)) * smoothstep(0.06, 0.22, dist) * (1.0 - smoothstep(0.003, 0.035, cam.water_depth));
    seen = mix(seen, water_column(mix(color, underwater_bg(ray), horizon), ray, dist), immersed);
  }
  return vec4f(seen, 1.0);
}
