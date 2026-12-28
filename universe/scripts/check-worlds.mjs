import assert from "node:assert/strict";

export function checkWorlds({ actions, tables: { Bodies: b, Flight, PlanetNN, Vista } }) {
  // Original Meridian links and exact f32 bookmark axes projected from
  // the new AU-scaled fjord, ice ridge and lava field orbits.
  actions.reset();
  const keys = Array.from(b.key).filter((_, i) => b.radius[i] > 0);
  assert.deepEqual(keys, [
    2935655285, 690234344, 2813346823, 4093970939,
    4019833156, 3787552136, 3763077224, 3969595704, 3944149473, 3946707582, 3954941382,
    3371690343, 3336098871,
  ]);
  const cameras = [
    [0.60410893, 0.744548082, -0.284078658, 0.238116562, -0.50884372, -0.827271879],
    [-0.751468599, 0.633904219, -0.182921767, -0.65972501, -0.725156903, 0.197257131],
    [0.272867084, 0.944790304, -0.181424513, 0.847790718, -0.325283945, -0.418856978],
  ];
  for (const [slot, expected] of cameras.entries()) {
    actions.visit(0, 0, 0, slot);
    const pose = [...Flight.normal.slice(0, 3), ...Flight.tangent.slice(0, 3)];
    assert.deepEqual(pose, expected.map(Math.fround));
  }

  // Compare a decoded surface with the weighted sum of its seven
  // independent end members, keeping the plate coordinates fixed.
  const channels = ["ridge", "canyon", "karst", "mesa", "crater", "caldera", "shelf"];
  const basis = channels.map(c => channels.map(k => Number(c === k)));
  const directions = [[0, 1, 0], [-0.6, 0, -0.8], [1 / 3, -2 / 3, 2 / 3]];
  let samples = 0;
  for (let x = 1; x <= 16; x++) {
    actions.seed_system(x, -3, 491);
    for (let j = 0; j < 24; j++) {
      if (!b.radius[j] || b.climate[j] === 7) continue;
      const weights = channels.map(name => b["morph_" + name][j]);
      if (weights.filter(w => w > 0.01).length < 2) continue;
      for (const n of directions) {
        const actual = actions.surface_height(j, ...n);
        let blend = 0;
        for (const [i, unit] of basis.entries()) {
          blend += weights[i] * actions.planet_height(b.key[j], ...n, ...unit, b.morph_warp[j]);
        }
        // Each final product can round down by one binary grid step.
        assert(Math.abs(actual - blend) <= 7 / 1048576, "Terrain ignored the decoded mixture");
        samples++;
      }
    }
  }
  assert(samples >= 300);

  // Both networks write the full hidden vector on every inference.
  // A sentinel catches a redundant evaluation even on identical inputs.
  actions.visit(6, 0, 0, 2);
  assert(b.ocean_frac[2] > 0);
  for (const net of [PlanetNN, Vista]) net.hidden.fill(2);
  for (let tick = 0; tick < 720; tick++) {
    if (tick === 120) actions.dive_ocean();
    actions.step(1 / 120);
    const clearance = tick < 120 ? 0.12 : 0.018;
    assert(Flight.height[0] >= Math.fround(Flight.seabed[0] + Math.fround(clearance)));
  }
  assert.equal(Flight.submerged[0], 1);
  for (const net of [PlanetNN, Vista]) assert(net.hidden.every(x => x === 2));
  actions.reset();
  console.log("Verified Meridian bookmarks,", samples, "mixtures and zero decoder or vista calls in flight");
}
