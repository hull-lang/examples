// @hull-structs "../sim/main.hull"

@group(0) @binding(0) var cells: texture_storage_3d<rgba8unorm, write>;

// Gradient Perlin noise. Wrap lattice coordinates before hashing so the
// precomputed volume and its first two derivatives meet at every face.
fn gradient(k: vec3u, delta: vec3f) -> f32 {
  let key = k.x + 131u * k.y + 17161u * k.z;
  let v = vec3f(rand_key(key, 1u), rand_key(key, 2u), rand_key(key, 3u)) - 0.5;
  return dot(v * inverseSqrt(max(1e-6, dot(v, v))), delta);
}

fn humidity(p: vec3f, frequency: u32) -> f32 {
  let x = p * f32(frequency);
  let t = fract(x);
  let w = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
  let a = vec3u(x) & vec3u(frequency - 1u);
  let b = (a + 1u) & vec3u(frequency - 1u);
  let x00 = mix(gradient(a, t), gradient(vec3u(b.x, a.yz), t - vec3f(1,0,0)), w.x);
  let x10 = mix(gradient(vec3u(a.x,b.y,a.z), t - vec3f(0,1,0)), gradient(vec3u(b.xy,a.z), t - vec3f(1,1,0)), w.x);
  let x01 = mix(gradient(vec3u(a.xy,b.z), t - vec3f(0,0,1)), gradient(vec3u(b.x,a.y,b.z), t - vec3f(1,0,1)), w.x);
  let x11 = mix(gradient(vec3u(a.x,b.yz), t - vec3f(0,1,1)), gradient(b, t - 1.0), w.x);
  return 0.5 + 1.26 * mix(mix(x00, x10, w.y), mix(x01, x11, w.y), w.z);
}

// Cellular solids. Evaluate a jittered, periodic lattice once. The closest
// two sites describe both a rounded billow and the edges of fractured stone.
@compute @workgroup_size(4, 4, 4)
fn bake_cells(@builtin(global_invocation_id) id: vec3u) {
  let p = (vec3f(id) + 0.5) * (8.0 / vec3f(textureDimensions(cells)));
  let q = floor(p);
  let f = p - q;
  var nearest = 8.0;
  var next = 8.0;
  var color = 0.0;
  for (var i = 0u; i < 27u; i++) {
    let offset = vec3u(i % 3u, (i / 3u) % 3u, i / 9u);
    let cell = (vec3u(q) + offset + 7u) & vec3u(7u);
    let key = cell.x + cell.y * 8u + cell.z * 64u;
    let jitter = vec3f(rand_key(key, 7u), rand_key(key, 8u), rand_key(key, 9u));
    let delta = vec3f(offset) - f + 0.86 * jitter - 0.93;
    let d = dot(delta, delta);
    next = min(next, max(d, nearest));
    color = select(color, rand_key(key, 10u), d < nearest);
    nearest = min(nearest, d);
  }
  let radius = sqrt(nearest);
  let edge = sqrt(next) - radius;
  // The fourth channel is a periodic 3D fractal for the cloud march.
  let uv = p * 0.125;
  let field = humidity(uv, 4u) * 0.48 + humidity(uv.yzx, 8u) * 0.26
    + humidity(uv.zxy, 16u) * 0.17 + humidity(uv, 32u) * 0.09;
  textureStore(cells, id, vec4f(1.0 - radius, edge * 1.6, color, field));
}

// A trilinear sample at the centre of a 2x2x2 block is its exact mean.
// Each dispatch reads one level and writes a disjoint view of the next.
@group(0) @binding(1) var finer: texture_3d<f32>;
@group(0) @binding(2) var linear_smp: sampler;

@compute @workgroup_size(4, 4, 4)
fn filter_cells(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(cells);
  if (any(id >= size)) { return; }
  let uv = (vec3f(id) + 0.5) / vec3f(size);
  textureStore(cells, id, textureSampleLevel(finer, linear_smp, uv, 0.0));
}
