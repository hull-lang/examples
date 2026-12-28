// Exercise both consumers with real table views from the compiled flight.
import assert from "node:assert/strict";
import { OfflineAudioContext } from "node-web-audio-api";

export async function checkSound(engine, prog) {
  const { actions, tables } = prog;
  const { Bodies: b, Flight: f } = tables;
  function listen(x, j) {
    actions.visit(x, 0, 0, j);
    assert.equal(f.home[0], j);
    const dna = engine.soundDNA(tables);
    assert.deepEqual(dna, { wind: b.wind_hz[j], q: b.wind_q[j], surf: b.surf_depth[j] });
    assert(Object.values(dna).every(v => Number.isFinite(v) && v >= 0));
    return dna;
  }
  const home = listen(0, 0), away = listen(7, 2);
  assert(home.surf > 0 && away.surf > 0);
  // A trace gas pressure below the airless threshold must not make wind.
  const rock = listen(1, 4);
  assert(b.pressure_bar[4] > 0 && b.pressure_bar[4] < 0.003);
  assert.equal(rock.wind + rock.surf, 0);
  const sterile = listen(14, 1);
  assert(b.life_tier[1] === 0 && b.ocean_frac[1] > 0 && sterile.wind > 0);
  assert.equal(sterile.surf, 0);
  assert.deepEqual(listen(0, 0), home, "Revisit changed ambient sound");
  const render = async (dna, { mapOpen = false, warp = 0, splash = 1 } = {}) => {
    const rate = 24000;
    const ctx = new OfflineAudioContext(1, rate * 2, rate);
    let seed = 41;
    const mix = engine.createFlightSound(ctx, () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2**32));
    for (let i = 0; i < 120; i++) {
      const submerged = Number(i >= 60);
      mix.update({ speed: 0.12, height: submerged ? -0.04 : 0.08, submerged,
        warp, supercruise: 0, cruisePulse: 0, splash: i === 60 ? splash : 0, mapOpen }, i / 60, dna);
    }
    // Keep an owned copy. A later offline render can reuse the native
    // storage behind a channel view once its AudioBuffer is collected.
    const rendered = await ctx.startRendering();
    assert.equal(rendered.length, rate * 2);
    const pcm = new Float32Array(rendered.length);
    rendered.copyFromChannel(pcm, 0);
    const peak = pcm.reduce((m,x) => Math.max(m,Math.abs(x)),0);
    if (mapOpen) assert.equal(peak, 0);
    else assert(peak > 0 && peak < 1);
    return pcm;
  };
  const initial = await render(home);
  assert.deepEqual(await render(home),initial);
  for (const field of Object.keys(home)) {
    assert.notEqual(home[field],away[field]);
    const variant = await render({ ...home, [field]: away[field] });
    const delta = variant.reduce((sum,x,i) => sum + (x-initial[i])**2,0);
    assert(delta > 1e-8,"Inaudible DNA control " + field);
  }
  const dryEntry = await render(home, { splash: 0 });
  assert.deepEqual(dryEntry.subarray(0, 24000), initial.subarray(0, 24000));
  assert(dryEntry.some((v, i) => Math.abs(v - initial[i]) > 0.001), "Missing splash");
  const warp = await render(home, { warp: 1 });
  assert(warp.some((v, i) => Math.abs(v - initial[i]) > 0.005), "Missing warp sound");
  const muted = await render(home, { mapOpen: true });
  assert(muted.subarray(24000).every(v => Math.abs(v) < 0.000001));
  // Replay the actual control signals, changing only the new sound layers.
  actions.visit(1712, 0, 0, 24);
  actions.lock_body(5);
  tables.Helm.boost[0] = tables.Helm.thrust[0] = 1;
  const flight = [];
  for (let i = 0; i < 8 * 120; i++) {
    actions.step(1 / 120);
    flight.push({ speed: f.speed[0], height: f.height[0], submerged: f.submerged[0], warp: f.warp[0],
      supercruise: f.supercruise[0], cruisePulse: f.cruise_pulse[0], splash: f.splash[0], dna: engine.soundDNA(tables) });
  }
  const replay = async (swell, pulse, mapOpen, mute) => {
    const ctx = new OfflineAudioContext(1, 8 * 24000, 24000);
    let seed = 41;
    const mix = engine.createFlightSound(ctx, () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2**32));
    for (const [i, s] of flight.entries()) {
      mix.update({ ...s, mapOpen, supercruise: s.supercruise * swell, cruisePulse: s.cruisePulse * pulse },
        i / 120, s.dna, mute);
    }
    const buffer = await ctx.startRendering();
    const pcm = Float32Array.from(buffer.getChannelData(0));
    assert(pcm.every((v, i) => Number.isFinite(v) && Math.abs(v) < 1 && (!i || Math.abs(v - pcm[i-1]) < 0.05)));
    return pcm;
  };
  const dry = await replay(0, 0, false, false);
  const swell = await replay(1, 0, false, false);
  const full = await replay(1, 1, false, false);
  assert(swell.some((v, i) => Math.abs(v - dry[i]) > 0.005), "Missing cruise swell");
  assert(full.some((v, i) => Math.abs(v - swell[i]) > 0.002), "Missing cruise pulse");
  assert((await replay(1, 1, true, false)).every(v => v === 0));
  assert((await replay(1, 1, false, true)).every(v => v === 0));
  console.log("Checked cruise swell, pulse, sample continuity and silent map/mute on an eight-second flight");
  console.log("Replayed deterministic Web Audio,", Object.keys(home).length, "ambient controls, splash, warp, mute and unclipped PCM");
  actions.reset();
}

export async function checkScout(engine, prog, controls) {
  const { ChartNodes: nodes, Flight, PlanetNN } = prog.tables;
  const before = nodes.flags.slice(), alpha = nodes.alpha.slice(), pose = Flight.normal.slice(), state = PlanetNN.unit.slice();
  assert.equal(controls.getScoutMatch(), 0);
  assert(controls.likeCurrentWorld());
  assert.equal(controls.getScoutMatch(), 1);
  const rows = Array.from(nodes.flags.subarray(0, nodes.len), (v,i) => {
    assert.equal(v & 65535, before[i]);
    assert((v >>> 16) > 0 && (v >>> 16) <= 255);
    return [i, controls.getScoutMatch(i)];
  });
  assert.deepEqual(nodes.alpha,alpha);
  assert.deepEqual(Flight.normal,pose);
  assert.deepEqual(PlanetNN.unit,state);
  rows.sort((a,b) => b[1] - a[1]);

  // Compare all remote forecasts with the actual orbital environment.
  const reference = await engine.createProgram();
  const { System: s, Bodies: b } = reference.tables;
  reference.actions.reset();
  const observer = engine.createScout();
  const features = i => [
    Number(b.density[i] > 0), Number(s.star_count[0] > 1), b.liquid[i], b.aurora_strength[i],
    b.weather_intensity[i], Number(b.climate[i] === 7),
    b.flora_kind[i] && b.flora_kind[i] < 5 ? 0.5 + b.biolum_strength[i]/2 : 0, b.equilibrium_k[i],
  ];
  observer.like(features(0));
  const actual = [];
  for (const [i] of rows) {
    reference.actions.seed_system(nodes.sx[i],nodes.sy[i],nodes.sz[i]);
    let best = 0;
    for (let j = 0; j < s.planet_count[0]; j++) {
      const bits = prog.actions.chart_dna(i,j);
      assert.equal(bits & 7,b.climate[j]);
      assert.equal((bits >> 3) & 7,b.liquid[j]);
      assert.equal((bits >> 6) & 1,Number(b.density[j] > 0));
      assert(Math.abs((bits >>> 8)-b.equilibrium_k[j]) < 0.501);
      best = Math.max(best,observer.score(features(j)));
    }
    actual.push(best);
  }
  reference.dispose();
  const mean = values => values.reduce((s,x) => s+x,0)/values.length;
  const top = mean(actual.slice(1,65)), average = mean(actual);
  assert(top > average + 0.15);
  console.log("Scout checked",rows.length,"systems. Decoded cosine match",{top, average});
  prog.actions.pan_chart(1,0,0);
  assert.equal(nodes.flags[0] >>> 16, 0);
  controls.getScoutMatch();
  assert(nodes.flags.subarray(0, nodes.len).every(v => v >>> 16));
  prog.actions.pan_chart(-1,0,0);
  controls.getScoutMatch();
  for (const [i,score] of rows) assert.equal(controls.getScoutMatch(i),score);
}
