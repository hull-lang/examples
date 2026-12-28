// Initial conditions only. Once a route starts the policy can touch
// Helm controls, never the pose, ephemeris, velocities or contact state.
import assert from "node:assert/strict";

export const families = ["cliff", "corona", "sea", "moons", "giant", "cruise"];
export const dt = 1/120;
const unit = v => v.map(x => x/Math.hypot(...v));
export const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross = ([x,y,z],[a,b,c]) => [y*c-z*b,z*a-x*c,x*b-y*a];
const add = (a,b,scale) => a.map((v,i) => v + b[i]*scale);
const sub = (a,b) => a.map((v,i) => v-b[i]);
const centre = (b,i) => [b.pos[4*i],b.pos[4*i+1],b.pos[4*i+2]];
const basis = n => unit(cross(n, Math.abs(n[1]) > 0.9 ? [1,0,0] : [0,1,0]));

export function startRoute({ actions:a, tables:{Bodies:b, System:s, Flight:f, Helm:h} }, family, rng, sequence) {
  const sign = sequence%2 ? 1 : -1;
  const axis = Math.floor(sequence/2)%3;
  let normal, forward, up, height, speed, duration, grade, first, second;
  while (true) {
    const xyz = [rng.int(),rng.int(),rng.int()];
    if (family === "cruise" && sequence%12 < 6) xyz[axis] = sign > 0 ? 2147483647 : -2147483648;
    a.seed_system(...xyz);
    const slots = Array.from({length:s.planet_count[0]}, (_,i)=>i);
    const rock = slots.filter(i => b.climate[i] !== 7);
    const giant = slots.filter(i => b.climate[i] === 7);
    const pick = rows => rows[Math.floor(rows.length*rng.uniform())];
    let slot;
    if (family === "cliff") {
      slot = pick(rock);
      if (slot === undefined) continue;
      // Survey a Fibonacci sphere on real solid ground. The rise is
      // measured along the actual initial boosted strafe vector.
      const angle = 0.022/b.radius[slot];
      const phase = rng.uniform()*Math.PI*2;
      const samples = 2048;
      grade = 0;
      for (let k = 0; k < samples; k++) {
        const y = (k+0.5)*2/samples-1, lon = phase+k*2.39996323;
        const w = Math.sqrt(1-y*y);
        const n = [w*Math.cos(lon), y, w*Math.sin(lon)];
        const bed = a.surface_height(slot,...n);
        if (bed < 0.005) continue;
        const east = basis(n);
        const to = add(n.map(x => x*Math.cos(angle)),east,Math.sin(angle));
        const rise = (a.surface_height(slot,...to)-bed) / 0.022;
        if (rise <= grade) continue;
        grade = rise;
        normal = n;
        forward = unit(add(east,cross(east,n),-sign*0.55));
        up = normal;
        height = bed;
      }
      if (grade < 2) continue;
      const gap = 0.048 + rng.uniform()*0.044;
      height += gap;
      speed = a.speed_limit(gap,0);
      duration = 3;
    } else if (family === "corona") {
      if (s.star_count[0] !== 2) continue;
      slot = sign > 0 ? 24 : 25;
      const away = unit(sub(centre(b,slot),centre(b,49-slot)));
      normal = unit(add(away,basis(away),rng.uniform()-0.5));
      forward = unit(add(basis(normal),normal,-0.5));
      up = normal;
      height = (0.321+rng.uniform()*0.002)*b.radius[slot];
      speed = 0.14*b.radius[slot];
      duration = 4;
    } else if (family === "sea") {
      slot = pick(slots.filter(i => [1,2].includes(b.liquid[i])));
      if (slot === undefined) continue;
      normal = unit([rng.normal(),rng.normal(),rng.normal()]);
      if (a.surface_height(slot,...normal) > -0.13) continue;
      up = basis(normal);
      forward = unit(add(normal.map(x => -x),up,0.07));
      height = 0.025;
      speed = a.speed_limit(height,0);
      duration = 6;
    } else if (family === "moons") {
      slot = pick(giant);
      if (slot === undefined) continue;
      first = slot + (sign > 0 ? 8 : 16);
      second = slot + (sign > 0 ? 16 : 8);
      const one = sub(centre(b,first),centre(b,slot));
      const two = sub(centre(b,second),centre(b,slot));
      const route = sub(two,one);
      // Choose a chord on the same side of the giant. Enter the first
      // moon's reference frame on the way to the second, passing above it.
      if (dot(unit(one),unit(two)) < -0.25 || Math.hypot(...route) < 14*b.radius[first]) continue;
      up = unit(cross(one,two));
      const start = add(add(one,up,(3.4 + 0.45*rng.uniform())*b.radius[first]),unit(route),-4.8*b.radius[first]);
      // An outer moon can be nearer another planet than its parent.
      // Initialise in the closest planetary frame, preserving the chord.
      const eye = add(centre(b,slot),start,1);
      const gap = i => Math.hypot(...sub(eye,centre(b,i))) - b.radius[i];
      slot = slots.reduce((best,i) => gap(i) < gap(best) ? i : best);
      normal = unit(sub(eye,centre(b,slot)));
      height = gap(slot);
      forward = unit(sub(two,start));
      speed = a.speed_limit(4.3*b.radius[first],0);
      duration = 24;
    } else if (family === "giant") {
      slot = pick(giant);
      if (slot === undefined) continue;
      normal = unit([rng.normal(),rng.normal(),rng.normal()]);
      up = basis(normal);
      forward = unit(add(normal.map(x=>-x),up,0.1));
      // Alternate cloud-top plunges with recovery from deep downdrafts.
      height = sequence%3 ? 0.05 + 0.04*rng.uniform() : -1.72 - 0.23*rng.uniform();
      speed = a.speed_limit(height+4,0);
      duration = 7;
    } else {
      slot = 24;
      const start = xyz.map((_,i) => ((i === axis ? sign*0.45 : 0.36*(rng.uniform()-0.5))
        - a.star_offset(s.star[0],i))*a.sector_span(i));
      normal = unit(start);
      forward = unit(xyz.map((_,i) => i === axis ? sign : 0.09*(rng.uniform()-0.5)));
      up = basis(forward);
      height = Math.hypot(...start)-b.radius[slot];
      speed = 1.5*9.46073e12;
      duration = 1;
    }
    a.visit(...xyz,slot);
    a.take_control();
    f.normal.set(normal);
    f.remainder.fill(0);
    f.tangent.set(basis(normal));
    f.height[0] = height;
    f.forward.set(forward);
    f.up.set(up);
    f.right.set(unit(cross(forward,up)));
    f.speed[0] = speed;
    h.throttle[0] = h.boost[0] = h.thrust[0] = 1;
    a.step(0);
    assert.equal(f.home[0],slot,JSON.stringify({family,xyz,slot,sequence}));
    return {family,xyz,slot,sign,first,second,grade,speed,height,steps:duration/dt};
  }
}

// Residual policy controls around the manoeuvre under test. Reversals
// use the same accumulated pitch impulse as a cockpit mouse drag.
export function drive({Flight:f, Bodies:b, Helm:h}, route, k, [yaw,pitch,strafe,thrust]) {
  const {family,sign} = route;
  h.pan[0] += yaw * dt * 0.18;
  h.tilt[0] += pitch * dt * 0.14;
  h.strafe[0] = strafe*0.25;
  h.thrust[0] = 0.9 + thrust*0.1;
  if (family === "cliff") {
    h.strafe[0] = sign*(k === 0 ? 1 : 0.9+strafe*0.1);
    h.thrust[0] = 1;
  } else if (family === "corona") {
    h.tilt[0] -= dt*0.72;
  } else if (family === "sea") {
    const radial = dot(f.normal,f.forward);
    if ((f.water_depth[0] > 0.032 && radial < -0.2) || (f.height[0] > 0.026 && radial > 0.2)) {
      if (Math.abs(h.tilt[0]) < 0.1) h.tilt[0] += Math.PI + pitch*0.16;
    }
  } else if (family === "moons") {
    const home = f.home[0];
    const goal = sub(centre(b,route.second),centre(b,home));
    const target = unit(add(goal, f.normal, -b.radius[home]-f.height[0]));
    h.pan[0] += dt * (6 * dot(f.right,target) - 0.16*yaw);
    h.tilt[0] += dt * (6 * dot(f.up,target) - 0.12*pitch);
    h.strafe[0] *= 0.08;
  } else if (family === "giant") {
    if (k*dt < 4) {
      h.strafe[0] = sign*(0.92 + 0.08*strafe);
      h.pan[0] -= 12*dt*dot(f.normal,f.right);
      h.tilt[0] -= 12*dt*dot(f.normal,f.up);
    } else {
      h.throttle[0] = h.thrust[0] = h.boost[0] = 0;
      h.strafe[0] = 0;
    }
  }
}
