// Offline only. All three networks use output-major affine rows followed
// by their biases, with signed Q4.11 weights packed two per Hull word.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

// Reference for Hull's PCG RXS-M-XS. rand_f32 uses the high 24 bits.
export function hash32(key) {
  const state = (Math.imul(key, 747796405) + 2891336453) >>> 0;
  const word = Math.imul(state >>> ((state >>> 28) + 4) ^ state, 277803737);
  return (word >>> 22 ^ word) >>> 0;
}

export function random(seed) {
  const uniform = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed + 0.5) / 4294967296;
  };
  return {
    uniform,
    normal: () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform()),
    int: () => Math.floor(uniform() * 4294967296) | 0,
  };
}

export function adam(params) {
  const m = new Float64Array(params.length);
  const v = new Float64Array(params.length);
  let t = 0;
  return (gradient, rate) => {
    t++;
    const step = rate * Math.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t);
    for (let j = 0; j < params.length; j++) {
      const g = gradient[j];
      m[j] = 0.9 * m[j] + 0.1 * g;
      v[j] = 0.999 * v[j] + 0.001 * g * g;
      params[j] -= step * m[j] / (Math.sqrt(v[j]) + 1e-8);
      gradient[j] = 0;
    }
  };
}

// Two affine layers, tanh hidden units, logistic outputs. Backprop also
// returns the input gradient for the planet variational posterior.
export function network(n, h, k, rng) {
  const second = (n + 1) * h;
  const biases = second + h * k;
  const weights = new Float64Array(biases + k);
  const grad = new Float64Array(weights.length);
  const update = adam(weights);
  const dh = new Float64Array(h);
  const dx = new Float64Array(n);
  for (let i = 0; i < n * h; i++) weights[i] = rng.normal() * Math.sqrt(2 / (n + h));
  for (let i = second; i < biases; i++) weights[i] = rng.normal() * Math.sqrt(2 / (h + k));
  const buffer = () => ({ hidden: new Float64Array(h), out: new Float64Array(k) });
  function forward(x, { hidden, out }) {
    for (let j = 0; j < h; j++) {
      let u = weights[n * h + j];
      for (let i = 0; i < n; i++) u += weights[n * j + i] * x[i];
      hidden[j] = Math.tanh(u);
    }
    for (let j = 0; j < k; j++) {
      let u = weights[biases + j];
      for (let i = 0; i < h; i++) u += weights[second + h * j + i] * hidden[i];
      out[j] = 1 / (1 + Math.exp(-u));
    }
    return out;
  }
  function backward(x, { hidden, out }, dy) {
    dx.fill(0);
    dh.fill(0);
    for (let j = 0; j < k; j++) {
      const d = dy[j] * out[j] * (1 - out[j]);
      grad[biases + j] += d;
      for (let i = 0; i < h; i++) {
        const index = second + h * j + i;
        grad[index] += hidden[i] * d;
        dh[i] += weights[index] * d;
      }
    }
    for (let j = 0; j < h; j++) {
      const d = dh[j] * (1 - hidden[j] ** 2);
      grad[n * h + j] += d;
      for (let i = 0; i < n; i++) {
        grad[n * j + i] += x[i] * d;
        dx[i] += weights[n * j + i] * d;
      }
    }
    return dx;
  }
  return { weights, buffer, forward, backward, step: rate => update(grad, rate) };
}

function hull(...args) {
  execFileSync(process.execPath, ["../scripts/run-hull.mjs", "hull", ...args], { stdio: "inherit" });
}

export function pack(model, weights) {
  const file = "src/sim/" + model + "_nn.hull";
  const original = readFileSync(file, "utf8");
  const ints = Array.from(weights, x => Math.round(2048 * x));
  assert(ints.every(n => n >= -32768 && n < 32768), `out of range or non-finite weight [${Math.min(...weights)},${Math.max(...weights)}]`);
  const rows = [];
  for (let i = 0; i < weights.length; i += 16) {
    const words = [];
    for (let k = i; k < i + 16; k += 2) {
      const word = ((ints[k] & 65535) | (ints[k + 1] << 16)) >>> 0;
      words.push("0x" + word.toString(16).padStart(8, "0"));
    }
    rows.push("  " + model + "_row(" + i + ", " + words.join(", ") + ")");
  }
  const section = /  \/\/ BEGIN trained rows\n[\s\S]*?  \/\/ END trained rows/;
  assert(section.test(original), file);
  const source = original.replace(section, ["  // BEGIN trained rows", ...rows, "  // END trained rows"].join("\n"));
  if (source !== original) {
    writeFileSync(file, source);
    hull("fmt", "--write", file);
  }
  console.log(model, weights.length, "weights,", rows.length * 32, "packed bytes");
  return Float32Array.from(ints, x => (x | 0) / 2048);
}

let compilation = 0;
export async function compile(name) {
  const dir = "qa/train-" + name;
  hull("build", "src/sim/main.hull", "--target=wasm", "--format=esm", "--out=" + dir);
  return import(pathToFileURL(dir + "/program.js") + "?build=" + ++compilation);
}
