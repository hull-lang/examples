// @hull-structs "../sim/main.hull"

// Fast 120 Hz Retina HDR bloom pyramid + AgX tone map + warp split +
// subtle underwater optical refraction & breach splash vignette.
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var linear_smp: sampler;
@group(0) @binding(2) var bloom: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> cam: FlightSlab;
@group(0) @binding(4) var<storage, read> map_state: MapStateSlab;
@group(0) @binding(5) var<storage, read> worlds: BodiesSlab;
@group(0) @binding(6) var cells: texture_3d<f32>;
@group(0) @binding(7) var wrap_smp: sampler;

override edge_aa: u32 = 0u;

@group(0) @binding(8) var glow_map: texture_2d<f32>;

struct Pixel {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
}

@vertex
fn vs_post(@builtin(vertex_index) i: u32) -> Pixel {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return Pixel(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
}

fn sample_box(uv: vec2f, radius: f32) -> vec3f {
  let d = vec2f(radius) / vec2f(textureDimensions(src));
  let a = textureSampleLevel(src, linear_smp, uv + d, 0.0);
  let b = textureSampleLevel(src, linear_smp, uv - d, 0.0);
  let c = textureSampleLevel(src, linear_smp, uv + vec2f(d.x, -d.y), 0.0);
  let e = textureSampleLevel(src, linear_smp, uv + vec2f(-d.x, d.y), 0.0);
  return (a.rgb + b.rgb + c.rgb + e.rgb) * 0.25;
}

// Sample at equal radii on the axes and diagonals, with one central
// footprint. The weights sum to one at every level of the pyramid.
fn downsample(uv: vec2f) -> vec3f {
  let d = 2.0 / vec2f(textureDimensions(src));
  let x = vec2f(d.x, 0.0);
  let y = vec2f(0.0, d.y);
  let centre = textureSampleLevel(src, linear_smp, uv, 0.0).rgb;
  let axes = textureSampleLevel(src, linear_smp, uv + x, 0.0).rgb
    + textureSampleLevel(src, linear_smp, uv - x, 0.0).rgb
    + textureSampleLevel(src, linear_smp, uv + y, 0.0).rgb
    + textureSampleLevel(src, linear_smp, uv - y, 0.0).rgb;
  return 0.28 * centre + 0.09 * axes + 0.36 * sample_box(uv, 1.41421356);
}

@fragment
fn fs_bright(in: Pixel) -> @location(0) vec4f {
  let c = sample_box(in.uv, 1.0);
  let lum = max(c.r, max(c.g, c.b));
  return vec4f(c * smoothstep(0.56, 2.03, lum) / (1.0 + 0.16 * lum), 1.0);
}

@fragment
fn fs_blur(in: Pixel) -> @location(0) vec4f {
  return vec4f(downsample(in.uv), 1.0);
}

// Overlap adjacent footprints when filtering reflected radiance. A box
// chain leaves the horizon in a single row at each reduction. Magnified
// by a grazing wave, those rows become long stripes across the water.
@fragment
fn fs_mirror_mip(in: Pixel) -> @location(0) vec4f {
  let core = textureSampleLevel(src, linear_smp, in.uv, 0.0).rgb;
  return vec4f(mix(core, sample_box(in.uv, 1.21), 0.62), 1.0);
}

// AgX base look, linear sRGB primaries. Compress the gamut before
// mapping log exposure and undo the inset before the display transfer.
fn film(color: vec3f) -> vec3f {
  let inset = mat3x3f(0.84247906, 0.04232824, 0.04237565,
                      0.07843360, 0.87846864, 0.07843360,
                      0.07922375, 0.07916613, 0.87914297);
  let outset = mat3x3f(1.196879, -0.05289685, -0.05297164,
                      -0.09802088, 1.15190313, -0.09804345,
                      -0.09902974, -0.09896118, 1.15107367);
  let x = saturate((log2(max(inset * color, vec3f(1e-6))) + 12.47393) / 16.5);
  let curve = (((((15.5 * x - 40.14) * x + 31.96) * x - 6.868) * x + 0.4298) * x + 0.1191) * x - 0.00232;
  let contrast = pow(saturate(curve), vec3f(1.12));
  let luma = dot(contrast, vec3f(0.2126, 0.7152, 0.0722));
  let linear = pow(saturate(outset * mix(vec3f(luma), contrast, 1.13)), vec3f(2.2));
  return select(1.055 * pow(linear, vec3f(1.0 / 2.4)) - 0.055, 12.92 * linear, linear < vec3f(0.0031308));
}

// A radial Gaussian over six texel centres per axis. Each bilinear
// lookup combines a 2x2 block, giving 36 contributions in nine reads.
// Evaluate the weights for the actual subtexel position so even a 32x
// enlargement has no slope breaks along bilinear cell boundaries.
fn halo(uv: vec2f) -> vec3f {
  let size = vec2f(textureDimensions(bloom, 3));
  let pos = uv * size;
  let f = fract(pos - 0.5);
  let base = pos - f;
  // exp(-1.2 * distance^2), relative to the weight at index zero.
  let k = exp(-2.4);
  let s = exp(2.4 * (f - 0.5));
  let m1 = k / s;
  let m2 = k * m1 * m1;
  let p2 = k * s * s;
  let p3 = k * k * s * p2;
  let left = m2 + m1;
  let mid = 1.0 + s;
  let right = p2 + p3;
  let a = (base - 2.0 + m1 / left) / size;
  let b = (base + s / mid) / size;
  let c = (base + 2.0 + p3 / right) / size;
  let top = left.x * textureSampleLevel(bloom, linear_smp, a, 3.0).rgb
    + mid.x * textureSampleLevel(bloom, linear_smp, vec2f(b.x, a.y), 3.0).rgb
    + right.x * textureSampleLevel(bloom, linear_smp, vec2f(c.x, a.y), 3.0).rgb;
  let centre = left.x * textureSampleLevel(bloom, linear_smp, vec2f(a.x, b.y), 3.0).rgb
    + mid.x * textureSampleLevel(bloom, linear_smp, b, 3.0).rgb
    + right.x * textureSampleLevel(bloom, linear_smp, vec2f(c.x, b.y), 3.0).rgb;
  let bottom = left.x * textureSampleLevel(bloom, linear_smp, vec2f(a.x, c.y), 3.0).rgb
    + mid.x * textureSampleLevel(bloom, linear_smp, vec2f(b.x, c.y), 3.0).rgb
    + right.x * textureSampleLevel(bloom, linear_smp, c, 3.0).rgb;
  let sum = left + mid + right;
  return (left.y * top + mid.y * centre + right.y * bottom) / (sum.x * sum.y);
}

// The broad Gaussian spans 32 display pixels per source texel. Filter
// it at eight samples per texel before the full-size colour transform.
@fragment
fn fs_halo(in: Pixel) -> @location(0) vec4f {
  let inner = textureSampleLevel(bloom, linear_smp, in.uv, 1.35).rgb;
  return vec4f(inner * 0.34 + halo(in.uv) * 0.36, 1.0);
}

@fragment
fn fs_final(in: Pixel) -> @location(0) vec4f {
  let q = in.uv - 0.5;
  let r = dot(q, q);
  var uv = in.uv;
  let flight = select(1.0, 0.0, map_state.open == 1);
  let submerged = cam.submerged * flight;
  var bead = 0.0;
  var mist = 0.0;
  var foam = 0.0;

  let effective_warp = max(cam.warp, 0.72 * cam.supercruise) * flight;
  let drive = select(cam.warp, 0.0, cam.supercruise > 0.0) * flight;
  if (drive > 0.0) {
    let phase = cam.passage;
    let metric = vec2f(cam.aspect, 1.0);
    let axis = 0.5 * drive * vec2f(0.071 * sin(2.27 * phase), -0.036 * cos(2.87 * phase));
    let v = q * metric - axis;
    let wave = 2.0 * length(v) - 0.12 - 1.96 * smoothstep(0.29, 0.94, drive);
    let shock = 0.07 * drive * wave * exp(-wave * wave * 108.0);
    let roll = drive * (0.023 * sin(phase * 2.51) + 0.024 * cam.fold);
    let lens = mat2x2f(cos(roll), sin(roll), -sin(roll), cos(roll));
    let curved = lens * v * (1.0 - abs(roll) * cam.aspect + shock);
    uv = clamp(0.5 + (axis + curved) / metric, vec2f(0.0), vec2f(1.0));
  } else {
    // Steady radial distortion only. Keep the sight clear of the
    // hyperdrive roll, moving aperture and shock front.
    uv -= q * r * (0.043 * effective_warp);
  }

  if (worlds.lava_flag[cam.home] > 0.5 && cam.height < 6.0 && flight > 0.0) {
    // Trace the hot boundary layer along the view ray. A plume rises
    // from the projected melt, carrying its refractive gradient with it.
    let up = vec2f(dot(cam.normal, cam.right) / cam.aspect, -dot(cam.normal, cam.up));
    let below = textureSampleLevel(bloom, linear_smp, uv - up * 0.035, 2.82);
    let source = smoothstep(0.076, 0.53, below.r - 1.31 * below.g);
    if (source > 0.005) {
      let ray = normalize(cam.forward * cam.focal + 2.0 * (cam.right * q.x * cam.aspect - cam.up * q.y));
      let radius = worlds.radius[cam.home];
      let eye = cam.normal * (radius + cam.height);
      let rate = dot(cam.normal, ray);
      let span = min(5.3, cam.height / max(0.018, -rate));
      var offset = vec2f(0.0);
      for (var i = 0u; i < 4u; i++) {
        let p = eye + ray * (span * (0.534 + f32(i) * 0.143));
        let height = max(0.0, length(p) - radius);
        let gas = (p - normalize(p) * cam.time * 0.041) * 2.69;
        let vapor = textureSampleLevel(cells, wrap_smp, gas, 0.74);
        offset += (vapor.ag - 0.42) * exp(-height * 7.9);
      }
      uv += offset * vec2f(0.0018, 0.0039) * source * (1.0 - smoothstep(1.0, 6.0, cam.height));
    }
  }

  // Subtle underwater liquid lens refraction & surface-breach shimmer
  if (submerged > 0.02 || cam.splash * flight > 0.02) {
    let t = cam.time;
    let ripple = vec2f(sin(in.uv.y * 22.0 + t * 3.1), cos(in.uv.x * 18.0 - t * 2.6));
    let strength = cam.submerged * 0.0018 + cam.splash * 0.0065 * smoothstep(0.05, 0.45, r);
    uv = clamp(in.uv + ripple * strength, vec2f(0.001), vec2f(0.999));
  }
  let spray = smoothstep(0.018, 0.28, cam.splash) * flight;
  if ((submerged > 0.0 && submerged < 1.0) || spray > 0.0) {
    let ray = normalize(cam.forward * cam.focal + 2.0 * (cam.right * q.x * cam.aspect - cam.up * q.y));
    let d = dome_depth((cam.wave_h - cam.height) * 1000.0, dot(ray, cam.normal), dot(ray, cam.right), cam.time);
    let surface = vec2f(dot(cam.right, cam.normal) / cam.aspect, -dot(cam.up, cam.normal));
    // Bend both sides of the contact line without darkening the glass.
    mist = exp(-abs(d) * 32.0);
    uv += surface * (0.32 * d + 0.002) * mist;
    let wet_side = smoothstep(-0.104, 0.104, d);
    let sunward = saturate(dot(ray, cam.sun));
    bead = exp(-abs(d + 0.014) * 175.0) * (0.12 + 0.69 * pow(sunward, 8.0) * cam.sun_visible) * (1.0 - wet_side);
    // Air caught on the curved glass floats towards the upper edge.
    // Each bubble refracts the scene and catches light on its sunward lip.
    let aspect = vec2f(cam.aspect, 1.0);
    let rise = surface * aspect;
    let light = vec2f(dot(cam.sun, cam.right), -dot(cam.sun, cam.up));
    let lens = q * aspect * (1.0 + 0.36 * r);
    let sheet = spray * smoothstep(-0.045, 0.109, d);
    for (var i = 0u; i < 2u; i++) {
      let scale = select(12.0, 31.0, i == 1u);
      let travel = submerged * (0.06 + 0.21 * (1.0 - spray));
      let flow = lens - rise * travel * select(0.6, 1.0, i == 1u);
      let p = flow * scale + 0.23 * sin(flow.yx * 19.7 + cam.time * 4.1);
      let cell = vec2u(vec2i(floor(p)));
      let key = cell.x + cell.y * 65537u + i * 29173u;
      let size = rand_key(key, 0u);
      let radius = 0.025 + 0.061 * size * size;
      let xy = (fract(p) - 0.5 - 0.51 * (vec2f(rand_key(key, 1u), rand_key(key, 2u)) - 0.5)) / radius;
      let edge = length(xy);
      let strength = sheet * smoothstep(0.76, 1.02, rand_key(key, 3u) + 0.31 * mist);
      let lens_weight = strength * (1.0 - smoothstep(0.28, 1.0, edge));
      let highlight = xy - light * 0.41 - rise * 0.18;
      foam += lens_weight * (0.012 + 0.31 * exp(-24.0 * dot(highlight, highlight)));
      uv -= xy * (0.65 * radius / scale * lens_weight) / aspect;
    }
  }

  var c = textureSampleLevel(src, linear_smp, uv, 0.0).rgb;
  let split = q * r * (effective_warp * 0.003 + submerged * 0.0010);
  if (effective_warp > 0.001 || submerged > 0.1) {
    c.r = textureSampleLevel(src, linear_smp, clamp(uv + split, vec2f(0.001), vec2f(0.999)), 0.0).r;
    c.b = textureSampleLevel(src, linear_smp, clamp(uv - split, vec2f(0.001), vec2f(0.999)), 0.0).b;
  }

  // Estimate subpixel energy in HDR. Preserve coherent edges and reduce
  // isolated bright samples before the film curve expands dark contrast.
  // Skip on the Galaxy Map where analytic Gaussian stars are already smooth.
  var coherence = 0.0;
  if (flight > 0.0) {
    let texel = 1.0 / vec2f(textureDimensions(src));
    let luminance = vec3f(0.2126, 0.7152, 0.0722);
    if (cam.view_h > 1440.0) {
      // Retina is already 2x supersampled; 2 diagonal half-texel bilinear taps
      // cover all 4 cardinal neighbours in 1/3 the HDR bandwidth.
      let d = texel * 0.5;
      let a = textureSampleLevel(src, linear_smp, uv + d, 0.0).rgb;
      let b = textureSampleLevel(src, linear_smp, uv - d, 0.0).rgb;
      let mean = (a + b) * 0.5;
      let subpixel = abs(dot(c - mean, luminance)) / (0.018 + dot(mean + c, luminance));
      coherence = abs(dot(a - b, luminance));
      let isolated = saturate(1.0 - coherence / (0.02 + 4.0 * abs(dot(c - mean, luminance))));
      c = mix(c, mean, (0.32 + 0.36 * isolated) * smoothstep(0.013, 0.136, subpixel));
    } else {
      let dx = vec2f(texel.x, 0.0);
      let dy = vec2f(0.0, texel.y);
      let east = textureSampleLevel(src, linear_smp, uv + dx, 0.0).rgb;
      let west = textureSampleLevel(src, linear_smp, uv - dx, 0.0).rgb;
      let north = textureSampleLevel(src, linear_smp, uv + dy, 0.0).rgb;
      let south = textureSampleLevel(src, linear_smp, uv - dy, 0.0).rgb;
      let mean = (north + south + east + west) * 0.25;
      let subpixel = abs(dot(c - mean, luminance)) / (0.018 + dot(mean + c, luminance));
      coherence = abs(dot(north - south, luminance)) + abs(dot(east - west, luminance));
      let isolated = saturate(1.0 - coherence / (0.02 + 4.0 * abs(dot(c - mean, luminance))));
      c = mix(c, mean, (0.32 + 0.36 * isolated) * smoothstep(0.013, 0.136, subpixel));
      // Follow the luminance contour. Retain the centre at isolated stars
      // and limit the tangent filter to the local HDR range.
      if (edge_aa != 0u && coherence > 0.045 + 0.2 * dot(mean, luminance)) {
        let tangent = vec2f(dot(north - south, luminance), dot(west - east, luminance));
        let step = normalize(tangent) * (dx + dy) * 0.85;
        let pair = 0.5 * (textureSampleLevel(src, linear_smp, uv + step, 0.0).rgb
          + textureSampleLevel(src, linear_smp, uv - step, 0.0).rgb);
        c = mix(c, clamp(pair, min(c, mean), max(c, mean)), 0.56);
      }
    }
  }
  let aura = textureSampleLevel(glow_map, linear_smp, uv, 0.0).rgb;
  let vignette = 1.0 - (0.68 + 0.42 * submerged) * r;
  let scatter = select(0.37, 0.81, cam.home >= 24 && flight > 0.0);
  var glow = (c + aura * scatter) * vignette * 0.92;
  let pulse = cam.cruise_pulse * flight;
  if (pulse > 0.001) {
    let d = length(q * vec2f(cam.aspect, 1.0)) - (0.1 + 0.87 * (1.0 - pulse));
    let ring = 0.007 * exp(-120.0 * d * d);
    glow += pulse * (0.16 * aura + vec3f(0.47, 0.8, 1.0) * ring);
  }
  let scan = cam.scan_pulse * flight;
  if (scan > 0.001) {
    let progress = 1.0 - scan;
    let dist = length(q * vec2f(cam.aspect, 1.0));
    let wave = 1.48 * progress;
    let lead = exp(-pow((dist - wave) * 320.0, 2.0));
    let wake = exp(-max(0.0, wave - dist) * 52.0) * step(dist, wave);
    let edge_lock = smoothstep(0.028, 0.16, coherence) * exp(-pow((dist - wave) * 58.0, 2.0));
    let env = smoothstep(0.0, 0.05, progress) * smoothstep(0.0, 0.28, scan);
    glow += env * (vec3f(0.52, 1.38, 1.55) * lead + vec3f(0.12, 0.56, 0.68) * (0.09 * wake + 0.55 * edge_lock));
  }
  if (mist > 0.001) {
    let sun = smoothstep(-0.09, 0.22, dot(cam.sun, cam.normal));
    glow = mix(glow, sample_box(uv, 0.002 * cam.view_h), mist * 0.14);
    glow += vec3f(0.74, 0.91, 1.0) * sun * (0.16 * bead + 0.003 * mist);
  }
  glow += foam * vec3f(0.38, 0.76, 0.86) * smoothstep(-0.13, 0.24, dot(cam.normal, cam.sun));


  let grain = fract(52.9829189 * fract(dot(in.pos.xy, vec2f(0.06711056, 0.00583715)))) - 0.5;
  return vec4f(film(glow) + grain * (1.4 / 255.0), 1.0);
}
