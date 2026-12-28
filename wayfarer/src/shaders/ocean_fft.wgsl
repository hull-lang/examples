// Three non-overlapping directional spectra at 1420, 187.3 and 23.1 m.
// The IFFT reconstructs signed height and horizontal displacement in metres.
// The last pass derives surface slopes and the full 2x2 folding determinant.

struct OceanParams {
  time: f32,
  wind_speed: f32,
  patch_size: f32,
  chop_lambda: f32,
  seed: u32,
  k_min: f32,
  k_max: f32,
  gravity: f32,
}

@group(0) @binding(0) var<uniform> params: OceanParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var mip1: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var mip2: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var mip3: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var short_waves: texture_2d<f32>;
@group(0) @binding(7) var wrap_smp: sampler;

const N: u32 = 256u;
const TAU: f32 = 6.28318530718;
const SIGMA_OVER_RHO: f32 = 0.0000728;

var<workgroup> scratch: array<vec4f, 512>;

fn hash_u32_fft(v: u32) -> u32 {
  var x = v * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  return (x >> 22u) ^ x;
}

fn rand01(x: u32, y: u32, salt: u32) -> f32 {
  let h = hash_u32_fft(x ^ (y * 65537u) ^ (salt * 131071u));
  return max(0.00001, f32(h & 0x00ffffffu) / 16777216.0);
}

fn gauss2(ix: i32, iy: i32, salt: u32) -> vec2f {
  let ux = u32(ix & 255);
  let uy = u32(iy & 255);
  let u1 = rand01(ux, uy, salt);
  let u2 = rand01(ux, uy, salt + 7919u);
  let r = sqrt(-2.0 * log(u1));
  return vec2f(r * cos(TAU * u2), r * sin(TAU * u2));
}

// Horvath/Tessendorf JONSWAP + directional swell spectrum amplitude h0(k).
fn jonswap_h0(kx: f32, kz: f32, ix: i32, iy: i32) -> vec2f {
  let k_len = sqrt(kx * kx + kz * kz);
  if (k_len < params.k_min || k_len >= params.k_max) { return vec2f(0.0); }
  let u10 = max(3.5, params.wind_speed);
  let gravity = params.gravity;
  let fetch = 140000.0;
  let alpha = 0.076 * pow((u10 * u10) / (fetch * gravity), 0.22);
  let wp = 22.0 * pow((gravity * gravity) / (u10 * fetch), 0.3333333);
  let omega = sqrt(gravity * k_len + SIGMA_OVER_RHO * k_len * k_len * k_len);
  let dw_dk = (gravity + 3.0 * SIGMA_OVER_RHO * k_len * k_len) / (2.0 * max(0.0001, omega));
  let sigma = select(0.09, 0.07, omega <= wp);
  let offset = (omega - wp) / (sigma * wp);
  let r_exp = exp(-0.5 * offset * offset);
  let peak = pow(3.3, r_exp);
  let s_j = (alpha * gravity * gravity / pow(max(0.01, omega), 5.0))
    * exp(-1.25 * pow(wp / max(0.01, omega), 4.0)) * peak;

  let wind_ang = f32(params.seed & 1023u) * (TAU / 1024.0);
  let wind_dir = vec2f(cos(wind_ang), sin(wind_ang));
  let forward = max(0.0, dot(vec2f(kx, kz) / k_len, wind_dir));
  // Equal angular integrals for the wide chop and focused peak.
  let detuning = (omega / max(0.01, wp) - 1.0) / 0.65;
  let peak_focus = exp(-0.5 * detuning * detuning);
  let f2 = forward * forward;
  let spread = mix(0.5857 * f2, 0.9371 * f2 * f2 * f2, peak_focus) + 0.0127;
  // A low-frequency remote swell rides underneath the local wind sea.
  // Integrate variance over the discrete k-space cell, including both
  // quadratures and the Hermitian pair. No 1/N² after synthesis.
  let remote = (k_len - 0.016) / 0.004;
  let swell = 31.9 * exp(-0.5 * remote * remote);
  let dk = TAU / params.patch_size;
  let variance = (s_j * dw_dk + swell) * spread * dk * dk / k_len;
  return gauss2(ix, iy, params.seed) * (0.5 * sqrt(variance));
}

fn cmul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Cache h0(k) and conjugate h0(-k) on a planet change.
@compute @workgroup_size(8, 8)
fn fft_seed(@builtin(global_invocation_id) id: vec3u) {
  let i = (vec2i(id.xy) + 128) % 256 - 128;
  let k = vec2f(i) * (TAU / params.patch_size);
  let pos = jonswap_h0(k.x, k.y, i.x, i.y);
  let neg = jonswap_h0(-k.x, -k.y, -i.x, -i.y);
  textureStore(dst_tex, id.xy, vec4f(pos, neg.x, -neg.y));
}

@compute @workgroup_size(8, 8)
fn fft_evolve(@builtin(global_invocation_id) id: vec3u) {
  let i = (vec2i(id.xy) + 128) % 256 - 128;
  let k = vec2f(i) * (TAU / params.patch_size);
  let mag = length(k);
  let omega = sqrt(params.gravity * mag + SIGMA_OVER_RHO * mag * mag * mag);
  let phase = omega * params.time;
  let rot = vec2f(cos(phase), sin(phase));
  let h0 = textureLoad(src_tex, id.xy, 0);
  let h = cmul(h0.xy, rot * vec2f(1.0, -1.0)) + cmul(h0.zw, rot);
  let chop = vec2f(-h.y, h.x) * (params.chop_lambda / max(0.00001, mag));
  let dx = chop * k.x;
  let dz = chop * k.y;
  textureStore(dst_tex, id.xy, vec4f(h + vec2f(-dx.y, dx.x), dz));
}

fn rotate_pair(z: vec4f, w: vec2f) -> vec4f {
  return vec4f(cmul(z.xy, w), cmul(z.zw, w));
}

// Radix-4 Stockham autosort. Each lane transforms four inputs from
// both complex fields. Alternate 256-value banks so no lane reads a
// neighbour's output until the next stage's barrier.
fn stockham_1d(lane: u32, origin: vec2u, stride: vec2u) {
  for (var q = lane; q < N; q += N / 4u) {
    scratch[q] = textureLoad(src_tex, origin + stride * q, 0);
  }
  for (var stage = 0u; stage < 4u; stage++) {
    workgroupBarrier();
    let width = 1u << (2u * stage);
    let k = lane & (width - 1u);
    let angle = TAU * f32(k) / f32(4u * width);
    let w = vec2f(cos(angle), sin(angle));
    let w2 = cmul(w, w);
    let bank = (stage & 1u) * N;
    let at = bank + lane;
    let a = scratch[at];
    let c = rotate_pair(scratch[at + 128u], w2);
    let even = a + c;
    let across = a - c;
    let b = rotate_pair(scratch[at + 64u], w);
    let d = rotate_pair(scratch[at + 192u], cmul(w2, w));
    let odd = b + d;
    let diff = b - d;
    let quarter = vec4f(-diff.y, diff.x, -diff.w, diff.z);
    if (stage == 3u) {
      textureStore(dst_tex, origin + stride * lane, even + odd);
      textureStore(dst_tex, origin + stride * (lane + 64u), across + quarter);
      textureStore(dst_tex, origin + stride * (lane + 128u), even - odd);
      textureStore(dst_tex, origin + stride * (lane + 192u), across - quarter);
    } else {
      let base = N - bank + 4u * (lane - k) + k;
      scratch[base] = even + odd;
      scratch[base + width] = across + quarter;
      scratch[base + 2u * width] = even - odd;
      scratch[base + 3u * width] = across - quarter;
    }
  }
}

@compute @workgroup_size(64)
fn fft_horiz(@builtin(local_invocation_index) x: u32, @builtin(workgroup_id) row: vec3u) {
  stockham_1d(x, vec2u(0, row.x), vec2u(1, 0));
}

@compute @workgroup_size(64)
fn fft_vert(@builtin(local_invocation_index) y: u32, @builtin(workgroup_id) col: vec3u) {
  stockham_1d(y, vec2u(col.x, 0), vec2u(0, 1));
}

var<workgroup> surface: array<vec4f, 64>;

fn mean4(i: u32, step: u32) -> vec4f {
  return (surface[i] + surface[i + step] + surface[i + 8u * step] + surface[i + 9u * step]) * 0.25;
}

@compute @workgroup_size(8, 8)
fn fft_surface(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) i: u32) {
  let p = id.xy;
  let ex = vec2u(1, 0);
  let ez = vec2u(0, 1);
  let scale = 0.5 * f32(N) / params.patch_size;
  let dx = (textureLoad(src_tex, (p + ex) & vec2u(255u), 0) - textureLoad(src_tex, (p - ex) & vec2u(255u), 0)) * scale;
  let dz = (textureLoad(src_tex, (p + ez) & vec2u(255u), 0) - textureLoad(src_tex, (p - ez) & vec2u(255u), 0)) * scale;
  let jac = (1.0 + dx.y) * (1.0 + dz.z) - dx.z * dz.y;
  let slope = vec2f(dx.x * (1.0 + dz.z) - dz.x * dx.z, dz.x * (1.0 + dx.y) - dx.x * dz.y) / max(0.46, jac);
  let foam = 1.0 - smoothstep(0.46, 0.79, jac);
  let sample = vec4f(textureLoad(src_tex, p, 0).x, slope, foam);
  textureStore(dst_tex, p, sample);
  // Every reduction owns a disjoint quadrant. Keep foam coverage as well
  // as the mean normal for a continuously filtered minification footprint.
  surface[i] = sample;
  workgroupBarrier();
  if (all((p & vec2u(1u)) == vec2u(0))) {
    surface[i] = mean4(i, 1u);
    textureStore(mip1, p / 2u, surface[i]);
  }
  workgroupBarrier();
  if (all((p & vec2u(3u)) == vec2u(0))) {
    surface[i] = mean4(i, 2u);
    textureStore(mip2, p / 4u, surface[i]);
  }
  workgroupBarrier();
  if (i == 0u) { textureStore(mip3, p / 8u, mean4(0u, 4u)); }
}

// For a water column z, the projected area is det(I + z H) where
// H is the slope Jacobian. Cache its trace and determinant once per
// wave texel. The last two channels carry low-pass curvature and height
// for volume scattering. The IFFT column scratch is now free to reuse.
fn lens_slope(uv: vec2f) -> vec2f {
  let swell = textureSampleLevel(src_tex, wrap_smp, uv, 1.45).yz;
  let chop = textureSampleLevel(short_waves, wrap_smp, uv * 8.0, 3.0).yz;
  return 0.76 * swell + 0.12 * chop;
}

@compute @workgroup_size(8, 8)
fn fft_light(@builtin(global_invocation_id) id: vec3u) {
  let p = id.xy;
  let uv = (vec2f(p) + 0.5) / 256.0;
  let step = 0.1873 / 256.0;
  let x = vec2f(2.0 / 256.0, 0);
  let y = x.yx;
  let a = (lens_slope(uv + x) - lens_slope(uv - x)) / (4.0 * step);
  let b = (lens_slope(uv + y) - lens_slope(uv - y)) / (4.0 * step);
  let height = textureSampleLevel(src_tex, wrap_smp, uv, 3.0).x;
  let curvature = textureSampleLevel(src_tex, wrap_smp, uv, 2.0).x - height;
  textureStore(dst_tex, p, vec4f(a.x + b.y, a.x * b.y - a.y * b.x, curvature, height));
}
