// Quarter-res separable HDR bloom in three lobes, then ACES in one pass.

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<uniform> look: vec4f; // exposure, warp, time, grain
@group(0) @binding(3) var bloom: texture_2d<f32>;

struct Screen {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
}

@vertex
fn vs_post(@builtin(vertex_index) i: u32) -> Screen {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return Screen(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
}

fn soft(c: vec3f) -> vec4f {
  let peak = max(c.r, max(c.g, c.b));
  let w = 1.0 / (1.0 + peak);
  return vec4f(c * smoothstep(0.05, 1.1, peak), 1.0) * w;
}

// 4 x 4 box with a Karis weight, so single hot pixels do not flicker.
@fragment
fn fs_bright(in: Screen) -> @location(0) vec4f {
  let px = 1.0 / vec2f(textureDimensions(src));
  let a = soft(textureSampleLevel(src, smp, in.uv + px * vec2f(-1.0, -1.0), 0.0).rgb);
  let b = soft(textureSampleLevel(src, smp, in.uv + px * vec2f(1.0, -1.0), 0.0).rgb);
  let c = soft(textureSampleLevel(src, smp, in.uv + px * vec2f(-1.0, 1.0), 0.0).rgb);
  let d = soft(textureSampleLevel(src, smp, in.uv + px * vec2f(1.0, 1.0), 0.0).rgb);
  let sum = a + b + c + d;
  return vec4f(sum.rgb / sum.a, 1.0);
}

@fragment
fn fs_half(in: Screen) -> @location(0) vec4f {
  return vec4f(textureSampleLevel(src, smp, in.uv, 0.0).rgb, 1.0);
}

fn blur(uv: vec2f, d: vec2f) -> vec4f {
  var c = textureSampleLevel(src, smp, uv, 0.0).rgb * 0.19648;
  c += (textureSampleLevel(src, smp, uv + d * 1.41176, 0.0).rgb + textureSampleLevel(src, smp, uv - d * 1.41176, 0.0).rgb) * 0.2969;
  c += (textureSampleLevel(src, smp, uv + d * 3.29411, 0.0).rgb + textureSampleLevel(src, smp, uv - d * 3.29411, 0.0).rgb) * 0.09447;
  c += (textureSampleLevel(src, smp, uv + d * 5.17647, 0.0).rgb + textureSampleLevel(src, smp, uv - d * 5.17647, 0.0).rgb) * 0.01038;
  return vec4f(c, 1.0);
}

@fragment
fn fs_blur_x(in: Screen) -> @location(0) vec4f {
  return blur(in.uv, vec2f(1.0 / f32(textureDimensions(src).x), 0.0));
}

@fragment
fn fs_blur_y(in: Screen) -> @location(0) vec4f {
  return blur(in.uv, vec2f(0.0, 1.0 / f32(textureDimensions(src).y)));
}

fn aces(x: vec3f) -> vec3f {
  let a = vec3f(
    dot(x, vec3f(0.59719, 0.35458, 0.04823)),
    dot(x, vec3f(0.076, 0.90834, 0.01566)),
    dot(x, vec3f(0.0284, 0.13383, 0.83777)),
  );
  let b = (a * (a + 0.0245786) - 0.000090537) / (a * (0.983729 * a + 0.432951) + 0.238081);
  return clamp(vec3f(
    dot(b, vec3f(1.60475, -0.53108, -0.07367)),
    dot(b, vec3f(-0.10208, 1.10813, -0.00605)),
    dot(b, vec3f(-0.00327, -0.07276, 1.07602)),
  ), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_final(in: Screen) -> @location(0) vec4f {
  let q = in.uv - 0.5;
  let r2 = dot(q, q);
  // Lens dispersion only while the zoom is at warp speed.
  let split = q * r2 * look.y * 0.022;
  var c = vec3f(
    textureSampleLevel(src, smp, in.uv + split, 0.0).r,
    textureSampleLevel(src, smp, in.uv, 0.0).g,
    textureSampleLevel(src, smp, in.uv - split, 0.0).b,
  );
  c += textureSampleLevel(bloom, smp, in.uv, 0.0).rgb * 0.34;
  c += textureSampleLevel(bloom, smp, in.uv, 1.0).rgb * 0.26;
  c += textureSampleLevel(bloom, smp, in.uv, 2.0).rgb * 0.22;
  c *= look.x * (1.0 - 0.85 * r2);
  let m = aces(c * 1.35);
  let hi = 1.055 * pow(m, vec3f(1.0 / 2.4)) - 0.055;
  let s = select(hi, m * 12.92, m <= vec3f(0.0031308));
  let grain = fract(52.9829189 * fract(dot(in.pos.xy + look.z, vec2f(0.06711056, 0.00583715)))) - 0.5;
  return vec4f(s + grain * look.w, 1.0);
}
