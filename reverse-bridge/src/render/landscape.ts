import type { Place } from "./geometry";

const granite = [0xd19776, 0xd9aa84, 0xb38774, 0xcf9b74, 0xe7ba87, 0xbd907d];
const forest = [0x26736c, 0x4f8362, 0x24555b, 0x447d70, 0x559076, 0x6f9555, 0xb79538];
const turf = [0xacb566, 0xa0a856, 0x8eab61, 0xc7b468];

export function landscape(place: Place, gap: number, rise: number, river: number) {
  let seed = 31261;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  function pick(colors: number[]) {
    return colors[Math.floor(random() * colors.length)] ?? 0xffffff;
  }

  // Three overlapping bands of glacial ridges, all the way around the orbit.
  for (let layer = 0; layer < 3; layer++) {
    const peaks = 26 + 6 * layer;
    for (let i = 0; i < peaks; i++) {
      const a = ((i + 0.45 * random()) / peaks) * Math.PI * 2;
      const r = 81 + 37 * layer + random() * 32;
      const x = r * Math.sin(a), z = r * Math.cos(a);
      const top = 2 + 6 * layer + random() * 13 + 6 * Math.abs(Math.sin(a * 3));
      const w = 21 + 21 * random();
      place("summit", x, -19, z, w, top + 19, w * 0.79, 0xffffff, 0, random() * 6);
    }
  }
  for (const side of [-1, 1]) {
    const landing = side > 0 ? rise : 0;
    const edge = side * gap * 0.5;
    place("cliff_abutment", edge, landing, 0, 1, 1, 1, 0xffffff, 0, side > 0 ? Math.PI : 0);

    for (let i = -15; i <= 15; i++) {
      const z = i * 5.25;
      const near = Math.abs(z) < 9;
      const bend = Math.sin(z * 0.076) * Math.min(1, Math.abs(z) / 34) * 8;
      const surface = landing + Math.min(0.14 * Math.abs(z), 6) * (0.75 + random())
        - (z > 0 && z < 43 ? 3.2 : 0);
      for (let j = 0; j < 3; j++) {
        const radius = j === 0 ? 4.8 + 1.9 * random() : 10.4 + j * 2;
        const setback = (near ? 3.2 : random() * 3.2 - 2) + j * j * 6.6;
        const x = edge + side * (radius + setback) + bend;
        const natural = i === 0 ? landing - 1.05 : surface - 1.6 + 1.5 * random() + j * j * random();
        const height = Math.abs(z) < radius * 1.2 + 2.1 ? Math.min(landing - 1.26, natural) : natural;
        const bottom = river - 7;
        place("bluff", x, bottom, z, radius, height - bottom, radius, pick(granite), 0, random() * 6);
        const ground = height + 0.33;
        place("stone", x, height - 0.14, z, radius * 1.2, 1.25, radius * 1.2, pick(turf), 0, random() * 6);
        // Clusters in the shade of the ridge, with a clearing for the road.
        for (let k = 0; k < 6; k++) {
          const dx = (random() - 0.5) * radius, dz = (random() - 0.5) * radius;
          const size = 1.35 + random() ** 1.6 * 6.2;
          if (Math.abs(z + dz) < 3.5 || (z > 0 && z < 36 && j === 0 && dx * side < 0.1)) continue;
          place("pine", x + dx, ground - 0.5, z + dz, size, size, size, pick(forest), 0, random() * 6);
        }
      }
      if (i === 0) continue;
      // Columns of fractured sediment run down to a rock-strewn shoreline.
      for (let n = 0; n < 3; n++) {
        const width = 1.1 + 2.7 * random();
        const x = edge + side * (width + random() * 2 + (near ? 3.05 : -1.2)) + bend;
        const y = surface - random() * 6 - 1.4;
        const sz = z + 2.9 * (random() - 0.5);
        place("bluff", x, river - 5, sz, width, Math.max(2, y - river + 5), 3.4, pick(granite), 0, random() * 0.45);
        const d = (near ? 0.6 : 1) * (0.46 + 2.2 * random());
        place("stone", x - side * (width + random() * 1.8), river + random() * 0.57, sz,
          d, d * 1.32, d, 0x90888b, 0, random() * 6);
      }
    }

    // Roads beyond the concrete landing, with paint and roadside bollards.
    const x = edge + side * 24;
    place("box", x, landing - 1.76, 0, 36, 2.86, 4.06, 0xac947e);
    place("box", x, landing - 0.25, 0, 36, 0.5, 3.38, 0x63707a);
    for (const lane of [-1, 1]) {
      place("box", x, landing + 0.01, lane * 1.45, 36, 0.014, 0.09, 0xf5e4b5);
      for (let j = 0; j < 7; j++) {
        const px = edge + side * (7.8 + j * 4.2);
        place("box", px, landing + 0.09, lane * 1.81, 0.14, 1.45, 0.14, 0x33455b);
        place("box", px, landing + 0.73, lane * 1.81, 0.15, 0.27, 0.15, 0xffb235);
      }
    }
    for (let j = 0; j < 16; j++) {
      place("box", edge + side * (7.1 + 2 * j), landing + 0.012, 0, 1.07, 0.017, 0.085, 0xffb235);
    }
    for (let n = 0; n < 20; n++) {
      const width = 0.4 + 0.7 * random();
      place("stone", edge + side * (3.1 + 3 * random()), landing - 1.18 + random() * 0.44,
        (n % 2 ? 1 : -1) * (2.2 + random()), width, width, width, pick(granite), 0, random() * 6);
    }
  }
  // Finish flag on the far approach.
  const x = gap * 0.5 + 2.5;
  place("bolt", x, rise + 1.85, -1.74, 0.082, 3.7, 0.082, 0x394955);
  place("bolt", x, rise + 3.75, -1.74, 0.16, 0.15, 0.16, 0xffba31);
}

export function finishFlag(place: Place, gap: number, rise: number, time: number) {
  for (let i = 0; i < 6; i++) {
    const wave = time * 4.2 - i * 0.9;
    for (let j = 0; j < 4; j++) {
      place("box", gap * 0.5 + 2.605 + i * 0.214, rise + 3.49 - 0.21 * j + 0.045 * Math.sin(wave),
        -1.74 + 0.075 * Math.sin(wave), 0.222, 0.215, 0.043,
        (i + j) % 2 === 0 ? 0xfaf9ee : 0x142437, 0, 0.33 * Math.cos(wave));
    }
  }
}
