// Mirrored evolution strategies on the real Wasm flight envelope. One
// generation shares a frozen novelty archive. Neither sign can consume
// the other's discoveries. All poses and control inputs are replayable.
import assert from "node:assert/strict";
import { adam, compile, random } from "./train-utils.mjs";
import { dot, drive, dt, families, startRoute } from "./fuzz-routes.mjs";

const { createProgram } = await compile("curiosity");
const sim = createProgram();
const { actions:a, tables, memory } = sim;
const { System:s, Bodies:b, Flight:f, Helm:h, Orbits:o } = tables;
const slab = Buffer.from(memory.buffer);
a.reset();
const reset = a.hull_slab_hash();
const pristine = Buffer.from(slab);
const randomWorld = random(0x4a51203);
const rng = random(0xe54a1);
const span = [0,1,2].map(k => a.sector_span(k));
const address = () => [s.sx[0],s.sy[0],s.sz[0]];
const axes = [f.right,f.up,f.forward,f.normal];
// Orbits is a homogeneous AoSoA. Its dataOffset is table-relative.
const moving = [new Float32Array(o.bytes.buffer,o.bytes.byteOffset,o.bytes.byteLength/4)];
const fixed = [];
for (const [table,data] of Object.entries(tables)) {
  for (const [field,column] of Object.entries(data)) {
    if (!(column instanceof Float32Array)) continue;
    const changes = ["Flight","Helm","Patches"].includes(table) || (table === "Bodies" && field === "pos");
    (changes ? moving : fixed).push(column);
  }
}
function finite(columns) {
  for (const col of columns) {
    for (let k = 0; k < col.length; k++) {
      if (!Number.isFinite(col[k])) assert.fail("Non-finite float at slab byte " + (col.byteOffset+4*k));
    }
  }
}

// Re-evaluate every system reached by control input, including wrapped
// addresses. No stale atmosphere, niche or orbit may survive a rebase.
const visitedTiers = new Set(), visitedNiches = new Set();
function checkSystem() {
  const edge = o.get_axis(s.planet_count[0] - 1);
  assert(edge >= 150000 && edge <= 500000);
  assert.equal(s.habitability[0], a.galactic_field(...address()));
  for (let j = 0; j < 24; j++) {
    if (!b.radius[j]) continue;
    const axis = o.get_axis(j);
    if (j < 8) {
      const r = s.orbit_clear[0] + s.orbit_scale[0] * b.orbit_au[j] ** 0.72;
      assert(Math.abs(r - axis) < r * 0.000001);
    } else {
      const parent = b.radius[j & 7];
      assert(axis >= 3.39999 * parent && axis <= 5.67001 * parent);
    }
    const tier = b.life_tier[j];
    const niches = b.has_sky_life[j] | b.has_land_life[j] << 1 | b.has_sea_life[j] << 2;
    visitedTiers.add(tier);
    visitedNiches.add(niches);
    assert.equal(tier === 3, niches !== 0);
    if (tier < 2) assert.equal(b.flora_kind[j] + b.has_reef[j] + b.biolum_strength[j], 0);
    if (!b.ocean_frac[j]) {
      assert.equal(b.has_reef[j] + b.has_sea_life[j], 0);
      if (b.climate[j] !== 7) assert.equal(b.cloud_cover[j], 0);
    }
    if (b.has_sky_life[j]) assert(b.air_density[j] / b.gravity[j] > 0.095);
    if (b.has_land_life[j]) assert(b.gravity[j] < 2.2 * 9.81 && b.climate[j] !== 7);
    if (b.has_sea_life[j]) assert(b.ocean_flag[j] && !b.lava_flag[j]);
    if (b.density[j]) assert(b.hill_km[j] > 12 * b.roche_km[j]);
  }
}

// Sweep the relative chord against each moving centre, including both
// sets of bodies across a floating-origin change. Use sub-metre terrain
// samples whenever the chord enters the surface relief band.
function sweep(x,y,z, dx,dy,dz, j, radius, climate) {
  if (!radius) return;
  const d2 = dx*dx + dy*dy + dz*dz;
  const t = d2 ? Math.max(0,Math.min(1,-(x*dx + y*dy + z*dz)/d2)) : 0;
  const gap = Math.hypot(x+t*dx,y+t*dy,z+t*dz) - radius;
  if (j >= 24) {
    assert(gap >= 0.32*radius - radius*3e-7,"Entered corona exclusion shell at " + (1+gap/radius) + " R");
  } else if (climate === 7) {
    assert(gap > -2,"Crossed giant pressure limit");
  } else if (gap < 5) {
    const distance = Math.sqrt(d2);
    // At a rebase the nearest centre lies at least 0.07 cells from
    // the face. A collision in that tick is itself a failed crossing.
    assert(distance < 1,"Unbraked high-speed solid approach");
    const intervals = Math.ceil(distance/0.0005);
    for (let i = 0; i <= intervals; i++) {
      const u = i/Math.max(1,intervals);
      const ax = x+u*dx, ay = y+u*dy, az = z+u*dz;
      const r = Math.hypot(ax,ay,az);
      const bed = a.surface_height(j,ax/r,ay/r,az/r);
      const floor = b.lava_flag[j] ? Math.max(0,bed) : bed;
      assert(r-radius-floor > 0,"Swept terrain collision at body " + j);
    }
  }
}
const previous = new Float64Array(27*3);
const oldRadius = b.radius.slice(), oldClimate = b.climate.slice();
const eye = k => {
  const j = f.home[0];
  // Include the sub-ulp chord used by the camera and velocity calculation.
  return b.pos[4*j+k]+(f.normal[k]+f.remainder[k])*(b.radius[j]+f.height[0]);
};
function remember() {
  oldRadius.set(b.radius);
  oldClimate.set(b.climate);
  const x = eye(0), y = eye(1), z = eye(2);
  for (let j = 0; j < 27; j++) {
    previous[3*j] = x-b.pos[j*4];
    previous[3*j+1] = y-b.pos[j*4+1];
    previous[3*j+2] = z-b.pos[j*4+2];
  }
}
function checkChord(before,star,height) {
  const x = eye(0), y = eye(1), z = eye(2);
  const cell = address();
  const changed = cell.some((c,k)=>c!==before[k]);
  if (changed) {
    finite(fixed);
    checkSystem();
    const world = [x,y,z].map((value,k) => {
      const delta = (cell[k]-before[k])|0;
      assert(Math.abs(delta) <= 1);
      const offset = delta + a.star_offset(s.star[0],k) - a.star_offset(star,k);
      return value + offset*span[k] - previous[3*24+k];
    });
    const speed = Math.hypot(...f.velocity.subarray(0,3));
    const tick = Math.min(dt,0.24*height/speed,0.06*span[1]/speed);
    for (let k = 0; k < 3; k++) assert(Math.abs(world[k]-f.velocity[k]*tick) < 0.000003*span[k], "Discontinuous rebase");
    for (let j = 0; j < 27; j++) {
      sweep(previous[3*j],previous[3*j+1],previous[3*j+2],...world,j,oldRadius[j],oldClimate[j]);
      sweep(x-b.pos[4*j]-world[0],y-b.pos[4*j+1]-world[1],z-b.pos[4*j+2]-world[2],...world,j,b.radius[j],b.climate[j]);
    }
  } else {
    for (let j = 0; j < 27; j++) {
      const mx = previous[3*j], my = previous[3*j+1], mz = previous[3*j+2];
      sweep(mx,my,mz,x-b.pos[4*j]-mx,y-b.pos[4*j+1]-my,z-b.pos[4*j+2]-mz,j,b.radius[j],b.climate[j]);
    }
  }
  return changed;
}

// A 12 -> 12 -> 4 tanh controller with six manoeuvre indicators and
// six live measurements. Perturbations change rates, thrust and strafe.
const inputs = new Float64Array(12), hidden = new Float64Array(12), output = new Float64Array(4);
const weights = Float64Array.from({length:208},()=>rng.normal()*0.27);
const update = adam(weights);
const grad = new Float64Array(weights.length);
function tick(route,k,policy) {
  for (let i = 0; i < 6; i++) inputs[i] = Number(families[i] === route.family);
  inputs[6] = Math.sin(k*dt*2.5);
  inputs[7] = Math.tanh(f.altitude[0]/0.15);
  inputs[8] = f.submerged[0];
  inputs[9] = f.heat[0];
  inputs[10] = f.pitch[0]/1.57;
  inputs[11] = Math.tanh(f.speed[0]/route.speed);
  for (let j = 0; j < 12; j++) {
    let u = policy[144+j];
    for (let i = 0; i < 12; i++) u += policy[j*12+i]*inputs[i];
    hidden[j] = Math.tanh(u);
  }
  for (let j = 0; j < 4; j++) {
    let u = policy[204+j];
    for (let i = 0; i < 12; i++) u += policy[156+j*12+i]*hidden[i];
    output[j] = Math.tanh(u);
  }
  drive(tables,route,k,output);
  if (route.family === "hover") {
    // Brake against the live policy, then let go of all three controls.
    h.brake[0] = Number(k >= 120 && k < 192);
    if (k >= 192) h.thrust[0] = h.strafe[0] = 0;
  }
  a.step(dt);
}

const archive = new Map();
const counts = Object.fromEntries(families.map(family=>[family,0]));
let rollouts = 0, ticks = 0, handoffs = 0, breaches = 0, crossings = 0, wrap = 0;
let nearest = Infinity, steepest = 0, deepest = 0, corona = Infinity;
function episode(route,policy) {
  const {family,slot,first,second} = route;
  let k = 0;
  try {
    const seen = new Set();
    let stress = 0, heat = 0, changes = 0, splashes = 0, progress = 0;
    let lowest = Infinity, highest = -Infinity, maxDepth = 0;
    const homes = [slot];
    const checkpoint = Math.floor(route.steps/(family==="moons"?12:2));
    let rewind, atRewind, stopped;
    finite(fixed);
    checkSystem();
    for (; k < route.steps; k++) {
      if (k === checkpoint) {
        rewind = Buffer.from(slab);
        atRewind = a.hull_slab_hash();
      }
      const cell = address(), star = s.star[0], time = f.time[0];
      const oldHeight = f.height[0], wet = f.submerged[0] > 0.5;
      remember();
      tick(route,k,policy);
      finite(moving);
      assert(f.time[0] > time && h.drive[0] === 0 && f.warp[0] === 0 && h.mode[0] === 1,"Lost free flight");
      for (const v of axes) assert(Math.abs(dot(v,v)-1) < 0.00001,"Degenerate flight axis");
      const j = f.home[0];
      assert(b.radius[j] > 0 && f.target_id[0] === j);
      if (j !== homes.at(-1)) homes.push(j);
      if (checkChord(cell,star,oldHeight)) {
        changes++;
        if (address().some((v,i)=>Math.abs(v-cell[i])>1)) wrap++;
      }
      const h0 = f.height[0], speed = Math.hypot(...f.velocity.subarray(0,3));
      const clearance = j >= 24 ? h0/b.radius[j]-0.32 : b.climate[j] === 7 ? h0+2 :
        h0 - (b.lava_flag[j] ? Math.max(0,f.seabed[0]) : f.seabed[0]);
      if (j < 24 && b.climate[j] !== 7) {
        const floor = b.lava_flag[j] ? 0.014 : b.ocean_flag[j] ? 0.006 : 0.01;
        assert(clearance >= floor-0.000001,"Analytic flare floor breached");
        nearest = Math.min(nearest,clearance);
      }
      if (family === "hover" && k >= 191) {
        assert.equal(Math.hypot(speed, f.speed[0], f.side_speed[0]), 0, "Residual thrust after braking");
        const pose = [...f.normal,...f.remainder,f.height[0]];
        if (stopped) assert.deepEqual(pose, stopped, "Drift after releasing brake");
        stopped = pose;
      }
      if (wet && f.submerged[0] <= 0.5) splashes++;
      progress += speed*dt;
      heat = Math.max(heat,f.heat[0]);
      maxDepth = Math.max(maxDepth,f.water_depth[0]);
      lowest = Math.min(lowest,h0);
      highest = Math.max(highest,h0);
      stress += family === "cruise" ? Math.min(1,speed/3.784292e13) : family === "sea" ? f.splash[0] :
        family === "moons" ? Number(j===first || j===second) : family === "corona" ? f.heat[0]/(1+500*clearance) :
        family === "giant" ? 1/(1+clearance) : 1/(1+30*clearance);
      const gap = Math.floor(Math.log2(1+1000*Math.max(0,clearance)));
      const pace = Math.floor(Math.log2(1+100*speed));
      seen.add([family,j,gap,pace,Math.round(f.pitch[0]*6),Math.floor(f.submerged[0]*4),Math.floor(5*f.heat[0]),changes].join());
      if (family === "moons" && j === second && h0 < 2*b.radius[j]) {
        k++;
        break;
      }
    }
    finite(fixed);
    assert(progress > 0 && rewind,"No motion or missing replay point");
    if (family === "cliff") {
      assert(route.grade >= 2 && progress > 0.1 && lowest < route.height + 0.01 && f.height[0] > route.height+0.015,
        "Stalled at cliff " + JSON.stringify({progress,lowest,highest,top:f.height[0],bed:f.seabed[0],pitch:f.pitch[0]}));
      steepest = Math.max(steepest,route.grade);
    } else if (family === "corona") {
      assert(heat > 0.99 && lowest/b.radius[slot] < 0.321 && progress > b.radius[slot]*0.1,"Missed thermal skim");
      corona = Math.min(corona,1+lowest/b.radius[slot]);
    } else if (family === "sea") {
      assert(maxDepth > 0.031 && splashes >= 1,"Failed to breach after plunge");
      breaches += splashes;
    } else if (family === "moons") {
      assert(homes.includes(first) && homes.at(-1) === second && f.height[0] < 2*b.radius[second],
        "Missed moon handoff " + JSON.stringify({homes, height:f.height[0]}));
      handoffs += homes.length-1;
    } else if (family === "giant") {
      assert(lowest < 0 && f.height[0] > lowest+0.11, "Failed pressure recovery " + JSON.stringify({lowest,end:f.height[0]}));
      deepest = Math.min(deepest,lowest);
    } else if (family === "hover") {
      assert(stopped && homes.length === 1 && progress > 0.01);
    } else {
      assert(changes > 0 && progress > span[1]*0.1,"Failed to cross sector boundary");
      crossings += changes;
    }
    const end = a.hull_slab_hash(), bytes = Buffer.from(slab);
    slab.set(rewind);
    assert.equal(a.hull_slab_hash(),atRewind);
    for (let i = checkpoint; i < k; i++) tick(route,i,policy);
    assert.equal(a.hull_slab_hash(),end,"Replay hash differs");
    assert(slab.equals(bytes),"Replay bytes differ");
    a.reset();
    assert.equal(a.hull_slab_hash(),reset,"Reset hash differs");
    assert(slab.equals(pristine),"Reset bytes differ");
    rollouts++;
    ticks += k;
    counts[family]++;
    let novelty = 0;
    for (const key of seen) novelty += 1/Math.sqrt(1+(archive.get(key) ?? 0));
    return { score:novelty/Math.sqrt(k)+3*stress/k, seen };
  } catch (error) {
    console.error("Reproduce with bun run fuzz",{rollouts,k,route,home:f.home[0],height:f.height[0]});
    throw error;
  }
}

const pairs = 4;
const candidate = new Float64Array(weights.length);
for (let generation = 0; generation < 9; generation++) {
  const discoveries = [];
  const sigma = 0.21/(1+0.08*generation);
  for (let pair = 0; pair < pairs; pair++) {
    const noise = Float64Array.from(weights,()=>rng.normal());
    for (const family of families) {
      const route = startRoute(sim,family,randomWorld,generation*pairs+pair);
      const start = Buffer.from(slab);
      let contrast = 0;
      for (const sign of [1,-1]) {
        slab.set(start);
        for (let i = 0; i < weights.length; i++) candidate[i] = weights[i] + noise[i]*sigma*sign;
        const {score,seen} = episode(route,candidate);
        discoveries.push(seen);
        contrast += score*sign;
      }
      for (let i = 0; i < weights.length; i++) grad[i] -= noise[i]*contrast/(2*sigma*pairs*families.length);
    }
  }
  for (const seen of discoveries) for (const key of seen) archive.set(key,1+(archive.get(key) ?? 0));
  update(grad,0.045);
  console.log("ES generation",generation+1,rollouts,"rollouts",archive.size,"novelty cells");
}
// Include a manual stop on each possible combination of air, land
// and sea life. Sea-only worlds are rare enough that exploratory
// rollouts can miss them entirely. Keep the trained policy live.
counts.hover = 0;
for (const [mask,[x,slot]] of [[0,1],[0,3],[6,11],[1,3],[3,0],[1,18],[1,1],[0,0]].entries()) {
  a.visit(x,0,0,slot);
  assert.equal(b.has_sky_life[slot] | b.has_land_life[slot]<<1 | b.has_sea_life[slot]<<2, mask);
  a.take_control();
  episode({family:"hover",xyz:[x,0,0],slot,speed:f.speed[0],steps:240},weights);
}
assert.equal(visitedTiers.size, 4);
assert.equal(visitedNiches.size, 8, "Niche masks visited: " + [...visitedNiches].sort());
assert(rollouts >= 200 && wrap > 0 && weights.every(Number.isFinite));
console.log("Verified finite states, swept clearance, progress, hash and byte parity on every rollout",{
  tiers:visitedTiers.size,nicheMasks:visitedNiches.size,counts,ticks,handoffs,breaches,crossings,signedWraps:wrap,steepest,nearestMetres:nearest*1000,corona,deepest,
});
sim.dispose();
