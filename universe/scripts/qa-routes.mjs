// Deterministic manual arrivals for the still and movie runs. After the
// initial pose these routes run through the same controls as a live flight.
const unit = v => v.map(n => n / Math.hypot(...v));
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const combine = (a, x, b, y) => a.map((v, i) => v * x + b[i] * y);
const cross = ([x, y, z], [a, b, c]) => [y * c - z * b, z * a - x * c, x * b - y * a];

export function arrival(prog, mode) {
  const { actions, tables } = prog;
  const { Flight: f, Bodies: b, Helm, System } = tables;
  const j = f.home[0], r = b.radius[j];
  actions.take_control();
  if (mode === "survey") {
    // A close orbit in the direction of the light. Show the northern jet
    // from above and carry the hot-giant view past its evening terminator.
    const pole = [...b.pole.slice(4 * j, 4 * j + 3)];
    const sun = unit([...b.pos.slice(4 * j, 4 * j + 3)].map(x => -x));
    const east = unit(cross(sun, pole));
    const noon = cross(pole, east);
    const hex = b.polar_hex[j] > 0.9;
    const evening = b.thermal_glow[j] > 0;
    const angle = evening ? 1.69 : 1.03;
    const normal = hex ? unit(combine(pole, 1, noon, 0.33))
      : combine(sun, Math.cos(angle), east, Math.sin(angle));
    f.normal.set(normal);
    f.height[0] = 1.12 * r;
    f.forward.set(normal.map(x => -x));
    f.up.set(pole);
    f.speed[0] = Helm.throttle[0] = 0;
  } else if (mode === "glints") {
    // All six planets share the same open patch of sky above the star.
    f.normal.set([0, 1, 0]);
    f.height[0] = 0.49 * r;
    f.forward.set(unit([0.99, -0.317, -0.154]));
    f.up.set([0, 1, 0]);
    f.speed[0] = Helm.throttle[0] = 0;
  } else if (mode === "ring") {
    const pole = [...b.pole.slice(4 * j, 4 * j + 3)];
    const light = unit([...b.pos.slice(4 * j, 4 * j + 3)].map(a => -a));
    const sunward = unit(combine(light, 1, pole, -dot(light, pole)));
    const tangent = cross(sunward, pole);
    const radial = unit(combine(sunward, 0.88, tangent, 0.48));
    const course = unit(combine(radial, -1, cross(radial, pole), 0.83));
    f.normal.set(unit(combine(radial, 1.82, pole, 0.003)));
    f.height[0] = 0.82 * r;
    f.forward.set(unit(combine(course, 1, pole, -0.102)));
    f.up.set(pole);
    f.speed[0] = r * 0.019;
    Helm.throttle[0] = f.speed[0] / (0.78 * actions.speed_limit(f.height[0] + 4, 0));
  } else if (mode === "ringDepth") {
    // Look across the inner ring, the pressure surface and the limb.
    const pole = [...b.pole.slice(4 * j, 4 * j + 3)];
    const east = unit(cross(pole, [0, 1, 0]));
    f.normal.set(unit(combine(east, 1, pole, 0.018)));
    f.height[0] = 104;
    f.forward.set(unit(combine(combine(east, -0.68, pole, -0.16), 1, cross(east, pole), 0.72)));
    f.up.set(pole);
    f.speed[0] = Helm.throttle[0] = 0;
  } else if (mode === "ridge") {
    // Look up the west wall of the fjord. Its near ridge cuts across
    // a distant cloud bank, including mixed coverage at the skyline.
    const normal = unit(combine(combine(f.normal, r, f.right, -1.62), 1, f.tangent, 0.5));
    f.normal.set(normal);
    f.height[0] = actions.surface_height(j, ...normal) + 0.095;
    f.forward.set(unit(combine(combine(f.tangent, 0.8, f.right, -0.6), 1, normal, 0.65)));
    f.up.set(normal);
    f.speed[0] = 0.02;
    Helm.throttle[0] = 0.15;
  } else if (mode === "squall" || mode === "crosswind") {
    // Keep the rain front and distant ridge in the crosswind shot.
    // Pitch the separate squall shot down to resolve the splash rings.
    const crosswind = mode === "crosswind";
    f.height[0] = 0.008;
    f.forward.set(crosswind ? f.tangent : unit(combine(f.forward, 1, f.normal, -0.43)));
    f.speed[0] = crosswind ? 0.001 : 0.003;
    Helm.throttle[0] = crosswind ? 0.01 : 0.017;
    Helm.strafe[0] = crosswind ? 0.19 : 0;
  } else if (mode === "pulsar") {
    const normal = unit([0.19, 0.24, 0.95]);
    f.normal.set(normal);
    f.height[0] = 3.3 * r;
    f.forward.set(normal.map(v => -v));
    f.up.set(unit([1, -0.02, -0.078]));
    f.speed[0] = r * 0.08;
    Helm.throttle[0] = 0.04;
  } else if (mode === "binary") {
    const companion = unit([...System.sun2_pos.slice(0, 3)]);
    const east = unit(cross(companion, [0, 1, 0]));
    const normal = unit(combine(east, 1, companion, -0.135));
    const across = unit(combine(companion, 1, normal, -dot(companion, normal)));
    f.normal.set(normal);
    f.height[0] = 0.535 * r;
    f.forward.set(unit(combine(normal, -0.64, across, 0.768)));
    f.up.set(cross(normal, across));
    f.speed[0] = r * 0.112;
    Helm.throttle[0] = 0.49;
  } else {
    throw new Error("Unknown manual route " + mode);
  }
  actions.step(0);
}

function ease(time) {
  const t = Math.max(0, Math.min(1, time));
  return t * t * (3 - 2 * t);
}

function steerToward({ Flight, Helm }, direction) {
  const forward = dot(direction, Flight.forward);
  const side = dot(direction, Flight.right);
  const up = dot(direction, Flight.up);
  Helm.pan[0] = Math.atan2(side, forward) * 0.48;
  Helm.tilt[0] = Math.atan2(up, Math.hypot(forward, side)) * 0.48;
}

// Follow the guided plunge, then bank along the shelf into a cove.
export function divePass(prog) {
  const { actions, tables: { Flight: f, Bodies: b, Helm } } = prog;
  actions.visit(-282, 0, 0, 1);
  actions.dive_ocean();
  const radius = b.radius[f.home[0]];
  const x = unit([...f.right.slice(0, 3)]);
  const y = [...f.normal.slice(0, 3)];
  const z = unit(cross(y, x));
  const point = (east, height, north) => combine(combine(x, east, y, radius + height), 1, z, north);
  const shoal = point(0.004, -0.152, 0.122);
  const shelf = point(-0.039, -0.152, 0.107);
  const cove = point(-0.029, -0.15, 0.111);
  const limit = actions.speed_limit(0, 1);
  let initial;
  return function steer(time) {
    if (time < 3) return;
    if (!initial) {
      actions.take_control();
      initial = [...f.forward.slice(0, 3)];
    }
    const entry = ease((time - 3) / 2.2);
    const turn = ease((time - 9) / 3.7);
    const bend = ease((time - 17) / 4.6);
    const eye = [0, 1, 2].map(k => (f.normal[k] + f.remainder[k]) * (radius + f.height[0]));
    const target = point(-0.009 - 0.003 * (time - 6), -0.137, 0.145);
    const along = point(-0.012, -0.138, 0.108 - 0.004 * (time - 16));
    const far = point(0.008, -0.14, 0.113);
    const heading = combine(combine(target, 1 - turn, along, turn), 1 - bend, far, bend);
    const aim = unit(combine(heading, 1, eye, -1));
    steerToward(prog.tables, unit(combine(initial, 1 - entry, aim, entry)));
    const bank = combine(shoal, 1 - turn, shelf, turn);
    const position = combine(combine(bank, 1, z, 0.032 * Math.sin(Math.PI * turn)), 1 - bend, cove, bend);
    const error = combine(position, 1, eye, -1);
    const gain = Math.min(0.71, 0.022 / Math.hypot(...error));
    const speed = dot(error, f.forward) * gain;
    Helm.throttle[0] = ((1 - entry) * 0.006 + entry * speed) / (limit * 0.78);
    Helm.strafe[0] = entry * dot(error, f.right) * gain / (limit * 0.55);
  };
}

// Climb out over the bay on Zaimalon II. Coordinates are kilometres
// in the initial tangent frame. Only the departure sets the eye directly.
export function fjordPass(prog) {
  const { actions, tables: { Flight: f, Bodies: b, Helm } } = prog;
  actions.visit(860, 0, 0, 1);
  actions.take_control();
  Helm.throttle[0] = f.speed[0] = 0;
  actions.step(0);
  const radius = b.radius[f.home[0]];
  const x = unit([...f.right.slice(0, 3)]);
  const y = [...f.normal.slice(0, 3)];
  const z = unit(cross(y, x));
  const point = (east, height, north) => combine(combine(x, east, y, radius + height), 1, z, north);
  const start = point(0.191, 0.054, 1.772);
  const sight = unit(combine(point(0.222, 0.029, 1.803), 1, start, -1));
  const end = point(2.202, 2.049, 0.687);
  const heading = unit(combine(end, 1, start, -1));
  const across = unit(combine(combine(x, 1, z, -0.35), 1, y, -0.22));
  f.normal.set(unit(start));
  f.remainder.fill(0);
  f.height[0] = Math.hypot(...start) - radius;
  f.forward.set(sight);
  const right = unit(cross(sight, y));
  f.right.set(right);
  f.up.set(unit(cross(right, sight)));
  actions.step(0);
  return function steer(time) {
    const eye = [0, 1, 2].map(k => (f.normal[k] + f.remainder[k]) * (radius + f.height[0]));
    const turn = ease((time - 1.71) / 2.7);
    const follow = ease((time - 10.2) / 2.5);
    const distance = Math.max(0, dot(combine(end, 1, eye, -1), heading));
    const approach = unit(combine(heading, 1 - follow, across, follow));
    steerToward(prog.tables, unit(combine(sight, 1 - turn, approach, turn)));
    const limit = actions.speed_limit(Math.min(f.height[0], f.altitude[0]), 0);
    const speed = ease((time - 2.86) / 1.26) * Math.min(0.68, 1.31 * distance);
    const demand = Math.min(1, speed / limit);
    Helm.boost[0] = Math.max(0, (demand - 0.78) / 0.62);
    Helm.throttle[0] = Math.min(1, demand / 0.78);
    Helm.strafe[0] = (0.004 * (1 - turn) + 0.006 * follow) / (0.55 * limit);
  };
}

// Keep the bay in view through the climb until the pilot levels off.
export function bayCamera(prog, seconds) {
  const { Flight: f } = prog.tables;
  const pitch = -0.87 * ease((seconds - 1.9) / 2.54) * ease((13.3 - seconds) / 3.1);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const ahead = [...f.forward.slice(0, 3)], up = [...f.up.slice(0, 3)];
  return {
    forward: combine(ahead, cp, up, sp),
    right: [...f.right.slice(0, 3)],
    up: combine(up, cp, ahead, -sp),
    zoom: 1,
  };
}

// Approach the ring along a cubic in the local frame. Fly the curve
// through pitch, yaw and throttle. No position is set after departure.
export function ringApproach(prog, seconds) {
  const { Flight: f, Bodies: b, Helm } = prog.tables;
  const r = b.radius[3];
  const pole = [...b.pole.slice(12, 15)];
  const sun = unit([...b.pos.slice(12, 15)].map(v => -v));
  const light = unit(combine(sun, 1, pole, -dot(sun, pole)));
  const radial = unit(combine(light, 0.88, cross(light, pole), 0.48));
  const course = unit(combine(unit(combine(radial, -1, cross(radial, pole), 0.83)), 1, pole, -0.102));
  const origin = [...f.normal.slice(0, 3)].map(x => x * (1 + f.height[0] / r));
  const end = combine(radial, 1.82, pole, 0.003);
  const approach = combine(end, 1, course, -1.14);
  const departure = combine(origin, 0.62, approach, 0.38);
  const endSpeed = 0.019;
  const linear = seconds * endSpeed / (3 * 1.14);
  prog.actions.take_control();
  Helm.strafe[0] = 0;
  Helm.throttle[0] = 0;
  return function steer(time) {
    const u = Math.min(1, time / seconds);
    const w = u * u * (3 - 2 * u) + linear * u * u * (u - 1);
    const rate = (6 * u * (1 - u) + linear * u * (3 * u - 2)) / seconds;
    const v = 1 - w;
    const a = combine(origin, v, departure, w);
    const m = combine(departure, v, approach, w);
    const c = combine(approach, v, end, w);
    const start = combine(a, v, m, w);
    const stop = combine(m, v, c, w);
    const target = combine(start, v, stop, w);
    const error = combine(target, 1, f.normal, -1 - f.height[0] / r);
    const velocity = combine(combine(stop, 1, start, -1), rate * 3, error, 1.8);
    const speed = Math.hypot(...velocity) * r;
    const direction = speed > 0.1 ? unit(velocity) : unit(combine(approach, 1, origin, -1));
    steerToward(prog.tables, direction);
    Helm.throttle[0] = Math.min(1, speed / (0.78 * prog.actions.speed_limit(f.height[0] + 4, 0)));
  };
}

// Follow the pilot with a stabilized lens. Carry up across changes of
// reference body, then ease into the ring plane and local horizon. Only
// the render basis changes. The pilot retains its own control frame.
export function trackingCamera(prog, fps) {
  const { Flight: f, Bodies: b } = prog.tables;
  const pole = [...b.pole.slice(12, 15)];
  let forward = [...f.forward.slice(0, 3)];
  let up = [...f.up.slice(0, 3)];
  return function frame(shot, progress) {
    const aim = [...f.forward.slice(0, 3)];
    // Start matching the ring plane while the transfer brakes. Both
    // orientation and turn rate carry through the change of controls.
    const align = shot === "transfer" ? ease((progress - 0.82) / 0.18) : 1;
    let target = aim;
    if (shot === "transfer") {
      // Lead the companion's lower limb into the upper third of the
      // frame before the flyby. Recover the pilot's aim on departure.
      const dip = ease((progress - 0.15) / 0.17) * ease((0.54 - progress) / 0.16);
      const look = unit(combine(aim, 1, up, -0.34 * dip));
      target = unit(combine(look, 1 - align, f.normal, -align));
    }
    if (shot === "giant") {
      const glide = ease((progress - 0.54) / 0.46);
      target = unit(combine(aim, glide, f.normal, glide - 1));
    }
    const speed = shot === "binary" ? 24 : 5.6;
    const alpha = 1 - Math.exp(-speed / fps);
    const next = unit(combine(forward, 1 - alpha, target, alpha));
    const right = unit(cross(next, up));
    const level = cross(right, next);
    const horizon = shot === "deck" || shot === "clouds" ? f.up : pole;
    const turn = Math.atan2(dot(right, horizon), dot(level, horizon));
    const weight = shot === "binary" ? 0 : shot === "deck" ? ease(progress / 0.04) : align;
    const roll = weight * 0.24 * Math.tanh(5 * turn) / fps;
    const vertical = combine(level, Math.cos(roll), right, Math.sin(roll));
    // Follow the lower limb as the pilot banks under the companion.
    // Keep the tracking basis independent of the lens inclination.
    const wide = shot === "bridge" ? ease((progress - 0.5) / 0.5)
      : shot === "transfer" ? ease((0.63 - progress) / 0.38) : 0;
    forward = next;
    up = vertical;
    const c = Math.cos(0.6 * wide), s = Math.sin(0.6 * wide);
    return {
      forward: combine(next, c, up, -s), right: cross(next, up),
      up: combine(up, c, next, s), zoom: 1 - 0.17 * wide,
    };
  };
}
