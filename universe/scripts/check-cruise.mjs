import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

// Aim using a row of the exact compute catalogue read by vs_star. No
// jump, guided transfer or target selection is used on any leg.
export function checkCruise(prog, { instruments, systemName, projectSystemPips }) {
  const { actions, tables: { Flight: f, Helm: h, System: s, Bodies: b, Orbits: orbits, Stars: stars, ChartNodes: nodes } } = prog;
  const unit = v => v.map(x => x / Math.hypot(...v));
  const tick = 1 / 120;
  const address = () => [s.sx[0], s.sy[0], s.sz[0]];
  const eye = () => [0, 1, 2].map(k => {
    const p = f.home[0];
    return b.pos[4 * p + k] + f.normal[k] * (b.radius[p] + f.height[0]);
  });
  function launch(dir, normal, distance) {
    actions.take_control();
    f.normal.set(normal);
    f.forward.set(dir);
    const up = Math.abs(dir[0]) > 0.85 ? [0, 0, 1] : [1, 0, 0];
    f.up.set(up);
    f.tangent.set(up);
    f.height[0] = distance - b.radius[24];
    f.speed[0] = 0;
    h.throttle[0] = h.thrust[0] = h.boost[0] = 1;
  }
  actions.visit(0, 0, 0, 24);
  actions.chart_stars_dispatch(0, stars.len);
  assert.equal(stars.len, 24 ** 3);
  const rowFor = ([x, y, z]) => (z + 12) * 576 + (y + 12) * 24 + x + 12;
  for (let i = 0; i < nodes.len; i++) {
    const row = rowFor([nodes.sx[i], nodes.sy[i], nodes.sz[i]]);
    assert.equal(actions.star_class(nodes.star[i]), Math.floor(stars.mag[row]));
    assert.equal(Math.fround(nodes.sx[i] + nodes.sub_x[i]), stars.x[row]);
    assert.equal(Math.fround(nodes.sy[i] + nodes.sub_y[i]), stars.y[row]);
    assert.equal(Math.fround(nodes.sz[i] + nodes.sub_z[i]), stars.z[row]);
  }
  const routes = [[[0, 0, 0], [4, -2, 1]], [[-314, -16, 7764], [1, 1, -4]]];
  const offsets = [[0.319, -0.235, 0.473], [-0.497, 0.438, -0.28], [0, 0, 0.00003]];
  const span = (x, k) => x * actions.sector_span(k);
  const targets = [];
  let locks = 0;
  for (let i = 0; i < stars.len; i++) {
    const delta = [i % 24 - 12, Math.floor(i / 24) % 24 - 12, Math.floor(i / 576) - 12];
    const star = actions.star_seed(...delta) >>> 0;
    const position = [stars.x[i], stars.y[i], stars.z[i]];
    assert.equal(Math.floor(stars.mag[i]), actions.star_class(star));
    position.forEach((x, k) => assert.equal(x, Math.fround(delta[k] + actions.star_offset(star, k))));
    if (delta.every(x => x === 0)) continue;
    if (Math.hypot(...position) < 10.5) targets.push({ delta, star, dir: unit(position.map(span)) });
    for (const offset of offsets) {
      const d = position.map((x, k) => x - offset[k]);
      if (Math.hypot(...d) >= 10.5) continue;
      const observer = offset.map(span);
      launch(unit(d.map(span)), unit(observer), Math.hypot(...observer));
      actions.step(0);
      assert.equal(f.lock_slot[0], 27, "No sight lock for " + delta);
      assert.deepEqual([f.lock_x[0], f.lock_y[0], f.lock_z[0]], delta);
      locks++;
    }
  }
  assert(locks > 14000);
  // The local aperture must not bleed into the background catalogue.
  const starRow = rowFor([4, 0, 0]);
  const ray = unit([stars.x[starRow], stars.y[starRow], stars.z[starRow]].map((x, k) => span(x - offsets[0][k], k)));
  const side = unit([ray[2], 0, -ray[0]]);
  const observer = offsets[0].map(span);
  for (const angle of [0.0149, 0.0151]) {
    launch(ray.map((x, k) => x * Math.cos(angle) + side[k] * Math.sin(angle)), unit(observer), Math.hypot(...observer));
    actions.step(0);
    assert.equal(f.lock_slot[0], angle < 0.015 ? 27 : -1);
    if (f.lock_slot[0] === 27) assert.deepEqual([f.lock_x[0], f.lock_y[0], f.lock_z[0]], [4, 0, 0]);
  }
  if (process.argv.includes("--all-stars")) {
    // Fly the entire visible catalogue. A planet or a companion can
    // occlude the primary once the system resolves. Record the first
    // close encounter in the requested system, preserving collisions.
    const approaches = { primary: 0, companion: 0, moon: 0, planet: 0 };
    let crossings = 0;
    for (const { delta, star, dir } of targets) {
      actions.visit(0, 0, 0, 24);
      launch(dir, dir, 100000);
      let x = 0, y = 0, z = 0;
      let entered = false, resolved = false, edge = 0;
      while (true) {
        actions.step(tick);
        assert.equal(f.warp[0] + h.drive[0], 0);
        if (x !== s.sx[0] || y !== s.sy[0] || z !== s.sz[0]) {
          assert(!entered, "Overshot system " + delta);
          [x, y, z] = address();
          assert(Math.abs(Math.hypot(...f.velocity.slice(0, 3)) / f.speed[0] - 1) < 0.000001);
          crossings++;
          entered = x === delta[0] && y === delta[1] && z === delta[2];
        }
        if (!entered) {
          assert.equal(f.lock_slot[0], 27);
          assert.equal(f.lock_x[0], delta[0]);
          assert.equal(f.lock_y[0], delta[1]);
          assert.equal(f.lock_z[0], delta[2]);
          continue;
        }
        const home = f.home[0];
        const distance = Math.hypot(...eye());
        if (!edge) {
          const last = s.planet_count[0] - 1;
          const axis = orbits.get_axis(last);
          assert(axis > 150000 && axis < 500000);
          edge = axis * (1 + b.eccentricity[last]) + 7 * b.radius[last];
        }
        if (distance < edge) resolved = true;
        if (resolved) assert(distance < edge * 1.01, "Left planetary system " + delta);
        const ratio = f.height[0] / b.radius[home];
        if (ratio >= (home === 24 ? 3 : home >= 24 ? 0.4 : 0.3)) continue;
        assert.equal(s.star[0], star);
        assert.deepEqual(address(), delta);
        assert.equal(instruments(prog).mode, "Manual");
        assert(resolved && ratio > (home >= 24 ? 0.059 : -0.01));
        const body = home === 24 ? "primary" : home >= 24 ? "companion" : home >= 8 ? "moon" : "planet";
        approaches[body]++;
        break;
      }
    }
    assert.equal(Object.values(approaches).reduce((a, b) => a + b), targets.length);
    console.log("All visible systems", { systems: targets.length, crossings, approaches });
  }
  for (let lane = 0; lane < 3; lane++) {
    for (const sign of [-1, 1]) {
      const origin = [0, 0, 0], delta = [0, 0, 0];
      origin[lane] = sign > 0 ? 2147483647 : -2147483648;
      delta[lane] = sign;
      routes.push([origin, delta]);
    }
  }
  let fastest = 0, crossings = 0, worst = 0, widest = Infinity;
  for (const [from, delta] of routes) {
    actions.visit(...from, 24);
    actions.chart_stars_dispatch(0, stars.len);
    const dest = delta.map((d, k) => (from[k] + d) | 0);
    const row = rowFor(delta);
    const star = actions.star_seed(...dest) >>> 0;
    const pos = [stars.x[row], stars.y[row], stars.z[row]];
    assert.equal(Math.floor(stars.mag[row]), actions.star_class(star));
    const v = pos.map((x, k) => (x - actions.star_offset(s.star[0], k)) * actions.sector_span(k));
    const dir = unit(v);
    launch(dir, dir, 100000);
    const relative = () => eye().map((x, k) => x / actions.sector_span(k) + actions.star_offset(s.star[0], k)
      + ((address()[k] - from[k]) | 0));
    let last = relative(), lastCell = from, peak = 0;
    for (let i = 0; i < 20 * 120; i++) {
      const previous = f.forward.slice();
      actions.step(tick);
      if (i === 0) {
        assert.equal(f.lock_slot[0], 27);
        assert.deepEqual([f.lock_x[0], f.lock_y[0], f.lock_z[0]], dest);
        assert.equal(instruments(prog).regime, "→ " + systemName(star, ...dest));
      }
      assert.equal(f.warp[0] + h.drive[0], 0, "Cruise invoked hyperdrive");
      assert.equal(instruments(prog).mode, "Manual");
      assert(Math.hypot(...previous.map((x, k) => x - f.forward[k])) < 0.005);
      peak = Math.max(peak, f.speed[0]);
      if (f.supercruise[0] > 0.99 && f.height[0] > 1e8) widest = Math.min(widest, f.focal[0]);
      const current = relative();
      const cell = address();
      if (lastCell.some((x, k) => x !== cell[k])) {
        const error = Math.hypot(...current.map((x, k) =>
          x - last[k] - f.speed[0] * tick * dir[k] / actions.sector_span(k)));
        assert(error < 0.000003, "Discontinuous sector rebase " + error);
        assert(Math.abs(Math.hypot(...f.velocity.slice(0, 3)) / f.speed[0] - 1) < 0.000001, "Speed lost at rebase");
        worst = Math.max(worst, error);
        crossings++;
      }
      last = current;
      lastCell = cell;
      if (s.star[0] === star && f.home[0] === 24 && f.height[0] < 3 * b.radius[24]) break;
    }
    assert(peak > 9.46e12, "Did not engage interstellar cruise");
    fastest = Math.max(fastest, peak);
    assert.deepEqual(address(), dest);
    assert.equal(s.star[0], star);
    assert.equal(f.home[0], 24);
    assert(f.height[0] < 3 * b.radius[24] && f.height[0] >= 0.06 * b.radius[24], "Missed star");
    assert.equal(f.lock_slot[0], -1);
  }
  assert(widest > 1.15 && widest < 1.26, "Missing manual high-speed lens pull");

  // A straight departure from a supergiant must escape the local
  // 1,400 km/s cap before reaching even one radius of altitude.
  actions.visit(36, 0, 0, 24);
  actions.take_control();
  f.forward.set(f.normal);
  f.up.set(f.tangent);
  h.thrust[0] = h.boost[0] = 1;
  for (let i = 0; i < 24; i++) actions.step(tick);
  assert.equal(f.home[0], 24);
  assert(f.lock_slot[0] === -1 || f.lock_slot[0] === 27);
  assert(f.height[0] < b.radius[24] && f.speed[0] > 1400);

  // Each glint in the six-planet conjunction is reachable from inside
  // the corona. Brake at the normal end of sight lock, five radii out.
  const glints = [];
  for (let target = 0; target < 6; target++) {
    actions.visit(1712, 0, 0, 24);
    const altitude = 1.49 * b.radius[24];
    const course = [0, altitude, 0].map((x, k) => b.pos[target * 4 + k] - x);
    launch(unit(course), [0, 1, 0], altitude);
    actions.step(0);
    assert.equal(f.lock_slot[0], target);
    assert(Math.abs(f.lock_km[0] - Math.hypot(...course)) < 0.1);
    while (f.lock_slot[0] === target && f.time[0] < 5) {
      actions.step(tick);
      assert.equal(f.warp[0] + h.drive[0], 0);
    }
    assert.equal(f.home[0], target);
    assert(f.height[0] > 3.9 * b.radius[target] && f.height[0] <= 4 * b.radius[target]);
    glints.push(Math.round(Math.hypot(...course)));
    h.brake[0] = 1;
    for (let i = 0; i < 60; i++) actions.step(tick);
    assert.equal(f.home[0], target);
    assert.equal(f.speed[0], 0);
    assert.equal(f.side_speed[0], 0);
    h.brake[0] = 0;
  }
  console.log("Corona sight locks and manual approaches in km", glints);

  // Approach moving bodies from high over the orbital plane.
  const local = [0, 1, 2, 3, 8, 9, 11, 19, 24, 25];
  let localSeconds = 0, longestKm = 0;
  for (const altitude of [140000, 260000, 430000]) {
    for (const target of local) {
      actions.visit(0, 0, 0, 24);
      const course = [0, altitude, 0].map((x, k) => b.pos[target * 4 + k] - x);
      const dir = unit(course);
      longestKm = Math.max(longestKm, Math.hypot(...course));
      launch(dir, [0, 1, 0], altitude);
      actions.step(tick);
      assert.equal(f.lock_slot[0], target);
      while (f.time[0] < 6 && (f.home[0] !== target || f.height[0] >= 3 * b.radius[target])) {
        actions.step(tick);
        assert.equal(f.warp[0] + h.drive[0], 0);
        const j = f.home[0];
        assert(f.height[0] > (j >= 24 ? 0.059 * b.radius[j] : 0), "Collision en route to " + target);
      }
      localSeconds = Math.max(localSeconds, f.time[0]);
      assert.equal(f.home[0], target, "Missed local body");
      assert(f.height[0] > 0 && f.height[0] < 3 * b.radius[target]);
    }
  }
  assert(longestKm >= 500000 && localSeconds < 5);
  console.log("Manual flight", { locks, routes: routes.length, local: 3 * local.length, longestKm, localSeconds, crossings, peakLyPerSecond: fastest / 9.46073e12, maxRebaseError: worst });

  // The glint and its button must agree on the same floating origin.
  const project = () => projectSystemPips(prog, 1600, 900);
  actions.visit(0, 0, 0, 0);
  f.height[0] = 35;
  assert.equal(project(), undefined);
  actions.lock_body(1);
  assert.equal(f.lock_slot[0], -1);
  f.height[0] = 35.01;
  assert.deepEqual(project().pips.map(p => p.slot), [1, 2, 3, 8, 16, 24, 25]);
  assert(!("horizon" in project()));
  actions.visit(0, 0, 0, 24);
  assert.deepEqual(project().pips.map(p => p.slot), [0, 1, 2, 3, 25]);
  assert(!("horizon" in project()));
  actions.lock_body(0);
  const edge = project().pips.find(p => p.locked);
  assert(!edge.onScreen && Number.isFinite(edge.rotation));
  assert(edge.screenX >= 20 && edge.screenX <= 1580 && edge.screenY >= 24 && edge.screenY <= 876);
  assert(Math.abs(Math.abs(edge.screenX - 800) - 780) < 1e-9 || Math.abs(Math.abs(edge.screenY - 450) - 426) < 1e-9);
  actions.lock_body(-1);
  assert.equal(f.lock_slot[0], -1);
  f.photo[0] = 1;
  assert.equal(project(), undefined);
  f.photo[0] = 0;
  actions.set_map_open(1);
  assert.equal(project(), undefined);
  actions.set_map_open(0);

  for (const input of ["pan", "tilt", "strafe", "brake", "thrust"]) {
    actions.visit(1712, 0, 0, 24);
    actions.lock_body(5);
    actions.step(tick);
    assert.equal(f.lock_slot[0], 5);
    h[input][0] = input === "thrust" ? -1 : 0.5;
    actions.step(tick);
    assert.equal(f.lock_slot[0], -1, "Lock persisted through " + input);
  }

  for (const angle of [0.0449, 0.0451]) {
    actions.visit(1712, 0, 0, 24);
    const altitude = 1.345 * b.radius[24];
    const dir = unit([b.pos[0], b.pos[1] - altitude, b.pos[2]]);
    const side = unit([dir[2], 0, -dir[0]]);
    launch(dir.map((x, k) => x * Math.cos(angle) + side[k] * Math.sin(angle)), [0, 1, 0], altitude);
    actions.step(0);
    const pip = project().pips[0];
    assert(pip.onScreen && Math.abs(pip.offAxisAngle - angle) < 1e-6);
    assert.equal(f.lock_slot[0] === 0, angle < 0.045);
    assert.equal(pip.locked, angle < 0.045);
  }

  // On a compact display, a fixed label below VI would cover IV.
  actions.visit(1712, 0, 0, 24);
  actions.lock_body(5);
  h.boost[0] = h.thrust[0] = 1;
  for (let i = 0; i < 120; i++) actions.step(tick);
  const visible = projectSystemPips(prog, 700, 394).pips.filter(p => p.onScreen);
  assert.deepEqual(visible.map(p => p.slot), [1, 2, 3, 4, 5]);
  for (const p of visible) {
    assert(p.labelY >= 8 && p.labelY <= 386);
    for (const other of visible) {
      assert(Math.abs(other.screenY - p.labelY) >= 17, "Label covers glint");
      if (p !== other) assert(Math.abs(other.labelY - p.labelY) >= 15, "Conjunction labels overlap");
    }
  }

  // Start at the normal 1.345 R skim. No injected speed, throttle, aim
  // or waypoint. Hold boost right through the moon lanes and into rest.
  const flights = [];
  for (const [x, y, z, target, star = 24] of [
    [1712, 0, 0, 0], [1712, 0, 0, 5], [0, 0, 0, 0], [2, 0, 0, 2],
    [1234567908, 1234567972, 1234567857, 1], [614, 0, 0, 2], [505, 0, 0, 5],
    [0, 0, 0, 3, 25],
  ]) {
    actions.visit(x, y, z, star);
    assert.equal(f.home[0], star);
    actions.lock_body(target);
    assert.equal(f.lock_slot[0], target);
    h.boost[0] = h.thrust[0] = 1;
    const parking = (b.climate[target] === 7 ? 3.72 : 2.3) * b.radius[target];
    let when = 0, stopped = 0, peak = 0, light = false, arrival = false;
    for (let i = 0; i < 10 * 120; i++) {
      const before = f.speed[0], lock = f.lock_slot[0], level = f.supercruise[0];
      actions.step(tick);
      assert.equal(f.warp[0] + h.drive[0], 0);
      assert(f.supercruise[0] >= 0 && f.supercruise[0] <= 1 && Math.abs(f.supercruise[0] - level) < 0.08);
      peak = Math.max(peak, f.supercruise[0]);
      if (before < 299792.46 && f.speed[0] >= 299792.46) {
        assert(f.cruise_pulse[0] > 0.9);
        light = true;
      }
      if (lock === target && f.lock_slot[0] < 0) {
        assert.equal(f.home[0], target);
        assert(f.cruise_pulse[0] > 0.9);
        arrival = true;
      }
      const pos = eye();
      for (let j = 24; j < 24 + s.star_count[0]; j++) {
        assert(Math.hypot(...pos.map((v, k) => v - b.pos[4 * j + k])) >= 1.06 * b.radius[j]);
      }
      if (f.home[0] === target) {
        assert(f.height[0] >= parking - 0.001, "Overshot parking orbit");
        if (!when && f.height[0] <= parking + 0.05 * b.radius[target]) when = f.time[0];
        if (when && !stopped && f.speed[0] === 0) stopped = f.time[0];
      }
    }
    assert(when >= 2.5 && when <= 8, "Star to parking orbit took " + when + " s");
    assert(stopped >= when && stopped <= 8, "Star to full stop took " + stopped + " s");
    assert(peak > 0.3 && f.warp_phase[0] > 0 && arrival);
    if (x === 1712 && target === 5) assert(light);
    assert(f.supercruise[0] < 1e-5 && f.cruise_pulse[0] < 1e-5);
    assert.equal(f.home[0], target);
    assert(Math.abs(f.height[0] - parking) < 0.001);
    assert.equal(f.speed[0] + Math.abs(f.side_speed[0]), 0);
    h[target % 2 === 0 ? "thrust" : "boost"][0] = 0;
    for (let i = 0; i < 12; i++) actions.step(tick);
    assert.equal(f.speed[0], 0, "Releasing one key restarted thrust");
    h.boost[0] = h.thrust[0] = 0;
    actions.step(tick);
    assert.equal(f.speed[0], 0);
    flights.push({ x, star, target, when, stopped, peak, light });
  }
  console.log("Stellar skim to parking orbit", flights);

  // Close hot giant should brake cleanly into exact 3.72 R parking orbit with zero hyperdrive.
  actions.visit(4817, 0, 0, 24);
  actions.lock_body(0);
  h.thrust[0] = h.boost[0] = 1;
  let stopped = 0;
  for (let i = 0; i < 8 * 120; i++) {
    actions.step(tick);
    assert.equal(f.warp[0] + h.drive[0], 0);
    if (!stopped && f.speed[0] === 0) stopped = f.time[0];
  }
  assert(stopped >= 2.5 && stopped <= 8);
  assert.equal(f.home[0], 0);
  assert(Math.abs(f.height[0] - 3.72 * b.radius[0]) < 0.001);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { loadEngine } = await import("./load-engine.mjs");
  const engine = await loadEngine();
  const prog = await engine.createProgram();
  try {
    prog.actions.reset();
    checkCruise(prog, engine);
  } finally {
    prog.dispose();
  }
}
