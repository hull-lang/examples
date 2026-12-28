// Centroid of liked worlds in centred, unitless DNA coordinates.
export type DNA = readonly [rings: number, binary: number, liquid: number, aurora: number,
  weather: number, giant: number, biodiversity: number, kelvin: number];

// Conditional means over the VAE prior, indexed by geology + 8 * solvent.
// The survey measures temperature and rings directly. The three remaining
// fields are forecasts until arrival. Refit with train-planet-vae.mjs.
const forecasts: Record<number, readonly [number, number, number]> = {
  // BEGIN climate means
  1: [1.066, 0.360, 0.070],
  3: [0.704, 0.453, 0.337],
  5: [0.000, 0.000, 0.000],
  7: [1.099, 0.907, 0.000],
  8: [0.407, 0.461, 0.512],
  14: [0.474, 0.411, 0.007],
  16: [0.854, 0.337, 0.652],
  20: [0.557, 0.321, 0.579],
  22: [0.950, 0.197, 0.009],
  27: [0.950, 0.676, 0.000],
  34: [0.523, 0.918, 0.000],
  // END climate means
};

export function survey(dna: number, binary: number): DNA {
  const forecast = forecasts[dna & 63];
  if (!forecast) throw new Error("Missing climate prior " + (dna & 63));
  return [(dna >> 6) & 1, binary, (dna >> 3) & 7, forecast[0], forecast[1],
    Number((dna & 7) === 7), forecast[2], dna >>> 8];
}

const solvent = [-0.45, 1, 0.9, 0.12, -1, 0.54];

export function createScout() {
  const sum = new Float64Array(8);
  const x = new Float64Array(8);
  let norm = 0;

  function project(v: DNA) {
    x[0] = 1.3 * (v[0] - 0.5);
    x[1] = 1.3 * (v[1] - 0.5);
    x[2] = solvent[v[2]] ?? 0;
    x[3] = (v[3] - 0.6) / 0.6;
    x[4] = (v[4] - 0.6) / 0.6;
    x[5] = 2 * v[5] - 1;
    x[6] = 2 * v[6] - 1;
    x[7] = Math.max(-1, Math.min(1, (v[7] - 235) / 170));
  }

  function like(features: DNA) {
    project(features);
    let squared = 0;
    for (let i = 0; i < x.length; i++) {
      const value = (sum[i] ?? 0) + (x[i] ?? 0);
      sum[i] = value;
      squared += value * value;
    }
    norm = Math.sqrt(squared);
  }

  function score(features: DNA) {
    if (!norm) return 0;
    project(features);
    let dot = 0, squared = 0;
    for (let i = 0; i < x.length; i++) {
      const value = x[i] ?? 0;
      dot += (sum[i] ?? 0) * value;
      squared += value * value;
    }
    return Math.max(0, Math.min(1, dot / (norm * Math.sqrt(squared))));
  }

  return { like, score };
}
