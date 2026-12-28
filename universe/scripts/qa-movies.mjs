// Render the same Hull simulation and Dawn graph as the still/benchmark
// suite. Live 120 Hz routes, a stabilized tracking camera on the binary
// flight and a moving chart dissolve over the arriving giant.
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { once } from "node:events";
import { mkdirSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pipeline } from "node:stream/promises";
import { checkRingMotion } from "./check-gpu.mjs";
import { capture as captureId, out } from "./load-engine.mjs";
import { measureFrames, openDawn } from "./qa-dawn.mjs";
import { arrival, bayCamera, divePass, fjordPass, ringApproach, trackingCamera } from "./qa-routes.mjs";

const dir = join(out, "movies");
const width = 1920, height = 1080;
// Two real integration steps per exposure, including both sides of
// every leg boundary. Half speed at 30 fps resolves the wave impact.
const hz = 120, fps = 30, sim_ticks_per_frame = 2;
// Only specify integer frame counts. Flight duration follows from them.
const films = [
  { name: "1-orbit-to-surface", shots: [["descent", 1710]] },
  { name: "2-surface-flight", shots: [["fjord", 1200]] },
  { name: "3-underwater-dive", shots: [["dive", 1500]] },
  { name: "4-stars-giants-rings", shots: [
    ["binary", 159], ["bridge", 364], ["transfer", 357], ["giant", 1080], ["ring", 186], ["deck", 1154], ["clouds", 810],
  ] },
  { name: "5-warp-and-map", shots: [["warp", 324], ["chart", 246]] },
];
const timing = process.argv.includes("--timing");
const filters = process.argv.slice(2).filter(option => option !== "--timing");
const selected = films.filter(({ name }) => !filters.length || filters.some(part => name.includes(part)));
assert(selected.length > 0, "No matching verification films");
const review = join(dir, "review");
mkdirSync(review, { recursive: true });
const dawn = await openDawn(width, height);
const { engine, prog, show, gpuErrors } = dawn;
const { Flight: f, Bodies: b, Helm, System, MapState } = prog.tables;
const a = prog.actions;
const report = { captureId, fps, hz, sim_ticks_per_frame, gpuErrors, ...(timing ? { timing: [] } : { width, height, films: [] }) };
const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];

function start(shot, duration) {
  if (shot === "chart") {
    assert.equal(Helm.drive[0], 0);
    assert.equal(System.sx[0], 2);
    a.set_map_open(1);
    // Inspect a nearby binary. The chart must hold that selection as
    // the active shell moves, including across integer boundaries.
    const nodes = prog.tables.ChartNodes;
    const target = nodes.sx.findIndex((x, i) => x === 4 && nodes.sy[i] === -1 && nodes.sz[i] === -3);
    assert(target > 0 && (nodes.flags[target] & 16) !== 0);
    MapState.selected_idx[0] = target;
    MapState.zoom[0] = 1.25;
    MapState.pan.set([0.41, 0.03, -0.26]);
    return;
  }
  // Bank below the binary plane. A head-on transfer carries the hot
  // companion across the whole frame in a fraction of a second.
  if (shot === "bridge") return time => {
    const t = time / duration;
    const steer = 6 * t * (1 - t) / (duration * hz);
    Helm.pan[0] -= 0.12 * steer;
    Helm.tilt[0] -= 0.36 * steer;
  };
  if (shot === "transfer") {
    assert.equal(f.home[0], 24);
    f.target_id[0] = 3;
    a.orbit_land();
    assert.equal(engine.instruments(prog).mode, "Transfer");
    return;
  }
  if (shot === "giant") {
    assert.equal(f.home[0], 3);
    assert.equal(engine.instruments(prog).mode, "Orbit");
    return ringApproach(prog, duration);
  }
  if (shot === "ring") {
    Helm.pan[0] = Helm.tilt[0] = 0;
    Helm.throttle[0] = 0.019 * b.radius[3] / (0.78 * a.speed_limit(f.height[0] + 4, 0));
    return;
  }
  if (shot === "deck") {
    a.orbit_land();
    assert.equal(engine.instruments(prog).mode, "Descent");
    return;
  }
  if (shot === "clouds") return; // Stay on the guided descent into a low skim.
  if (shot === "fjord") return fjordPass(prog);
  if (shot === "dive") return divePass(prog);
  a.visit(0, 0, 0, shot === "binary" ? 24 : 0);
  if (shot === "binary") {
    arrival(prog, shot);
    Helm.throttle[0] = 0.82;
    // Lead both limb crossings while lateral thrust builds from rest.
    Helm.strafe[0] = 0.61;
  } else if (shot === "warp" || shot === "descent") {
    a.orbit_land();
    // Pre-roll the real takeoff to establish the local orbital frame.
    while (engine.HULL_LAYOUT.enums.Motion[Helm.mode[0]] === "Climb") a.step(1 / hz);
    assert.equal(engine.instruments(prog).mode, "Orbit");
    if (shot === "descent") {
      f.height[0] = 1500;
      a.step(0);
      a.orbit_land();
    }
    if (shot === "warp") a.jump_to(2, 0, 0, 2);
  }
}

// Both the encoder and GPU benchmark use this exact sequence of camera
// positions, 120 Hz controls and lens stabilization.
function* flight(film) {
  let frame = 0, tick = 0;
  let camera, previousLens, priorLens;
  for (const [shot, length] of film.shots) {
    const duration = length * sim_ticks_per_frame / hz;
    const clock = f.time[0];
    const steer = start(shot, duration);
    if (frame > 0) assert.equal(f.time[0], clock, "Flight clock restarted on " + shot);
    if (shot === "binary") camera = trackingCamera(prog, fps);
    let distanceKm = 0;
    function advance(i) {
      const u = (i + 1) / length;
      const screen = (i + 1) / fps;
      const before = tick;
      for (let n = 0; n < sim_ticks_per_frame; n++) {
        const k = i * sim_ticks_per_frame + n;
        if (shot === "warp" && Helm.drive[0] === 0 && engine.instruments(prog).mode === "Orbit") {
          a.take_control();
          Helm.throttle[0] = 0.92;
          Helm.strafe[0] = -0.14;
        }
        steer?.(k / hz);
        if (shot === "chart") {
          const t = k / (hz * duration);
          const sweep = t * t * (3 - 2 * t);
          MapState.yaw[0] = 0.55 + 0.36 * sweep;
          MapState.pitch[0] = 0.34 + 0.13 * sweep;
          MapState.zoom[0] = 1.25 + 0.34 * sweep;
          const fade = Math.min(1, (1 - t) * 4);
          MapState.pan.set([0.41 * fade, 0.03 * fade, -0.26 * fade]);
        }
        const depth = f.submerged[0], splash = f.splash[0];
        a.step(1 / hz);
        tick++;
        if (shot === "dive") {
          const impulse = Math.min(1, Math.max(splash * Math.exp(-2.6 / hz), 3.5 * (f.submerged[0] - depth)));
          assert(Math.abs(f.splash[0] - impulse) < 1e-6, "Splash lost sync at tick " + tick);
        }
        if (shot === "fjord") distanceKm += Math.hypot(f.velocity[0], f.velocity[1], f.velocity[2]) / hz;
      }
      const dt_ticks = tick - before;
      assert.equal(dt_ticks, sim_ticks_per_frame);
      const step = dt_ticks / hz;
      const lens = shot === "fjord" ? bayCamera(prog, (i + 1) * step) : camera?.(shot, u);
      const focal = f.focal[0];
      const basis = [f.forward, f.right, f.up];
      const original = lens && basis.map(axis => axis.slice());
      if (lens) {
        f.focal[0] = focal * lens.zoom;
        lens.degrees = previousLens ? Math.max(...["forward", "up"].map(axis =>
          Math.acos(Math.min(1, dot(lens[axis], previousLens[axis]))) * 180 / Math.PI)) : 0;
        assert(lens.degrees < 4, "Camera cut at " + (frame + i) + " in " + shot);
        // Check changes in pan and roll speed across the entire flight,
        // including the first frames after a control handoff. Project
        // each unit vector through the lens at the recording resolution.
        if (priorLens) {
          const zoomChange = lens.zoom - 2 * previousLens.zoom + priorLens.zoom;
          assert(Math.abs(zoomChange) * width / 2 < 1, "Zoom jolt at " + (frame + i));
          for (const axis of ["forward", "up"]) {
            const change = lens[axis].map((v, j) => v - 2 * previousLens[axis][j] + priorLens[axis][j]);
            const pixels = Math.hypot(...change) * f.focal[0] * height * 0.5;
            assert(pixels < 1, "Camera jolt of " + pixels + " px/frame² at " + (frame + i));
          }
        }
        priorLens = previousLens;
        previousLens = lens;
        f.forward.set(lens.forward);
        f.right.set(lens.right);
        f.up.set(lens.up);
      }
      return {
        step, tick, dt_ticks, lens, screen, distanceKm,
        restore() {
          if (!original) return;
          f.focal[0] = focal;
          original.forEach((axis, k) => basis[k].set(axis));
        },
      };
    }
    yield { shot, frame, length, duration, advance };
    frame += length;
  }
}

async function* frames(film, traces) {
  let frame = 0;
  for (const { shot, length, duration, advance } of flight(film)) {
    const trace = { shot, frame, length, duration, sim_ticks_per_frame, samples: [] };
    const approach = [];
    traces.push(trace);
    if (frame === 0) {
      do { show.frame(dawn.view, 0); } while (!show.arrival.ready);
    }
    for (let i = 0; i < length; i++, frame++) {
      const { step, tick, dt_ticks, lens, screen, distanceKm, restore } = advance(i);
      if (shot === "fjord") trace.distanceKm = distanceKm;
      // The chart is a UI layer. Both sides of the dissolve advance on
      // the same clock, even while the chart crosses a sector boundary.
      let arriving;
      const opacity = shot === "chart" ? Math.min(1, screen / 1.2) : 0;
      if (shot === "chart" && opacity < 1) {
        MapState.open[0] = 0;
        show.frame(dawn.view, step);
        arriving = await dawn.pixels();
        MapState.open[0] = 1;
      }
      show.frame(dawn.view, step);
      const pixels = await dawn.pixels();
      if (arriving) {
        const mix = opacity * opacity * (3 - 2 * opacity);
        for (let k = 0; k < pixels.length; k++) {
          const a = arriving[k], c = pixels[k];
          pixels[k] = Math.round(Math.sqrt(a * a + mix * (c * c - a * a)));
        }
      }
      assert.equal(pixels.length, width * height * 4);
      assert.equal(gpuErrors.length, 0);
      const { flightRegime: regime, mode, hash } = engine.instruments(prog);
      const sample = {
        tick, dt_ticks, time: f.time[0], regime, mode, hash, height: f.height[0], speed: f.speed[0],
        cameraDegrees: lens?.degrees, chartOpacity: shot === "chart" ? opacity : undefined,
        heat: f.heat[0], submerged: f.submerged[0], warp: f.warp[0],
        supercruise: f.supercruise[0], cruisePulse: f.cruise_pulse[0],
        splash: f.splash[0], altitude: f.altitude[0], mapOpen: MapState.open[0] === 1,
        dna: engine.soundDNA(prog.tables),
      };
      assert(Number.isFinite(sample.height) && Number.isFinite(sample.speed));
      if (shot === "descent") {
        approach.push({
          focal: f.focal[0], forward: f.forward.slice(), up: f.up.slice(), right: f.right.slice(),
          eye: [0, 1, 2].map(k => (f.normal[k] + f.remainder[k]) * (b.radius[0] + f.height[0])),
        });
      }
      if (shot === "binary") {
        // The angle between world-space sightlines is independent of
        // camera orientation. A pan alone cannot pass this check.
        assert.equal(f.home[0], 24);
        sample.separation = Math.acos(dot(f.sun, f.sun2)) * 180 / Math.PI;
        const primary = b.radius[24] + f.height[0];
        const companion = Math.hypot(...[0, 1, 2].map(k => System.sun2_pos[k] - f.normal[k] * primary));
        const limbs = Math.asin(b.radius[24] / primary) + Math.asin(b.radius[25] / companion);
        sample.limbGap = sample.separation - limbs * 180 / Math.PI;
      }
      if (shot === "transfer") {
        // Recover the eye in the companion's ellipsoid frame. A grazing
        // transfer crosses both windings of the corona proxy several times.
        const home = f.home[0];
        const separation = Math.hypot(...System.sun2_pos.subarray(0, 3));
        const axis = [0, 1, 2].map(k => -System.sun2_pos[k] / separation);
        const [stretch, offset] = System.lobe_b;
        const p = axis.map((d, k) => {
          const eye = b.pos[4 * home + k] + f.normal[k] * (b.radius[home] + f.height[0]);
          return (eye - b.pos[4 * 25 + k]) / b.radius[25] - d * offset;
        });
        const axial = dot(p, axis) * (1 / stretch - 1);
        sample.companionRadii = Math.hypot(...axis.map((d, k) => p[k] + d * axial));
      }
      if (shot === "ring") {
        if (i === Math.floor(length / 2)) trace.dust = await checkRingMotion(dawn);
        sample.plane = dot(f.normal, b.pole.subarray(12, 15)) * (b.radius[3] + f.height[0]);
      }
      if (shot === "chart") {
        sample.center = engine.instruments(prog).mapCenter;
        const nodes = prog.tables.ChartNodes, i = MapState.selected_idx[0];
        assert.deepEqual([nodes.sx[i], nodes.sy[i], nodes.sz[i]], [4, -1, -3]);
      }
      if (shot === "warp") sample.fold = f.fold[0];
      if (shot === "fjord" || shot === "dive") {
        assert(sample.altitude >= 0.006, "Terrain contact at frame " + frame);
        assert(show.active.cull && show.active.shadows && show.active.ocean_fft, "Lost coastal passes at frame " + frame);
        if (sample.submerged === 1) assert(show.active.particles && !show.active.march);
      }
      if (shot === "clouds") {
        assert(show.active.march && show.active.reconstruction, "Lost the cloud deck at frame " + frame);
      }
      trace.samples.push(sample);
      restore();
      yield pixels;
    }
    const first = trace.samples[0], last = trace.samples.at(-1);
    const regimes = new Set(trace.samples.map(s => s.regime));
    if (shot === "descent") {
      assert(first.height > 1400 && last.height < 0.6 && last.speed < 0.2);
      assert(["Orbit", "Atmo", "Surface"].every(r => regimes.has(r)));
      // Find the starboard shore from the final flight path, then project
      // this one planet-space location through every recorded camera.
      const shore = (across) => {
        const p = [0, 1, 2].map(k => f.normal[k] * b.radius[0] + f.tangent[k] * 2.2 + f.right[k] * across);
        const n = p.map(x => x / Math.hypot(...p));
        return { n, elevation: a.surface_height(0, ...n) };
      };
      let sea = 0, land = 2.2;
      assert(shore(sea).elevation < 0 && shore(land).elevation > 0);
      while (land - sea > 0.0001) {
        const mid = (land + sea) / 2;
        if (shore(mid).elevation > 0) land = mid;
        else sea = mid;
      }
      trace.shore = shore((land + sea) / 2);
      assert(Math.abs(trace.shore.elevation) < 0.001);
      for (const [i, cam] of approach.entries()) {
        const v = trace.shore.n.map((n, k) => n * b.radius[0] - cam.eye[k]);
        const z = dot(v, cam.forward);
        const x = dot(v, cam.right) * cam.focal * height / (z * width);
        const y = dot(v, cam.up) * cam.focal / z;
        assert(z > 0 && Math.abs(x) < 0.9 && Math.abs(y) < 0.9, "Lost the shoreline at frame " + i);
        trace.samples[i].shoreNdc = [x, y];
      }
      console.log("Shoreline in frame throughout descent", trace.shore);
    }
    if (shot === "fjord") {
      assert(regimes.size === 1 && regimes.has("Surface"));
      const { distanceKm } = trace;
      assert(distanceKm > 1, "Fjord pass did not travel a kilometre");
      assert(first.height < 0.1 && last.height > 1.9, "Missed the climb over the bay");
      console.log("Bay crossing", distanceKm, "km", first.height, "to", last.height, "km above sea level");
    }
    if (shot === "dive") {
      assert(first.submerged === 0 && last.submerged === 1 && last.height < -0.04);
      // The impulse is the immersion rate per 120 Hz tick. The lens
      // shader reaches full spray at 0.28, near half immersion.
      const peak = trace.samples.reduce((max, s) => s.splash > max.splash ? s : max);
      assert.equal(first.splash, 0);
      assert(peak.splash >= 0.28 && Math.abs(peak.submerged - 0.5) < 0.06 && last.splash < 0.001);
      assert(trace.samples.filter(s => s.submerged > 0 && s.submerged < 1).length >= 3);
      assert(trace.samples.every((s, i, all) => !i || s.submerged >= all[i - 1].submerged), "Reversed waterline crossing");
      assert(trace.samples.every(s => s.dna.surf > 0));
      assert(trace.samples.some(s => s.submerged === 1 && s.altitude < 0.05), "Missed the shelf");
      console.log("Underwater shelf clearance", Math.min(...trace.samples.map(s => s.altitude)), "km");
    }
    if (shot === "binary") {
      assert(System.star_count[0] === 2 && last.heat > 0.72 && regimes.has("Corona"));
      assert(last.separation - first.separation > 15, "Insufficient binary parallax");
      assert(first.limbGap > 0 && last.limbGap > first.limbGap, "Photospheres should pull apart");
      console.log("Binary separation in degrees", first.separation, last.separation);
    }
    if (shot === "transfer") {
      assert.equal(first.mode, "Transfer");
      assert.equal(last.mode, "Orbit");
      assert.equal(f.home[0], 3);
      const radii = trace.samples.map(s => s.companionRadii);
      trace.coronaCrossings = radii.flatMap((r, i) =>
        i > 0 && (r <= 1.3) !== (radii[i - 1] <= 1.3) ? [trace.frame + i] : []);
      console.log("Companion corona crossings", trace.coronaCrossings, "closest", Math.min(...radii));
      assert(Math.min(...radii) > 1, "Transfer entered the companion's photosphere");
      assert.equal(trace.coronaCrossings.length, 4);
    }
    if (shot === "giant") {
      assert(b.climate[3] === 7 && regimes.has("Orbit"));
      assert(trace.samples.every(s => s.query === engine.encodeAddress(0, 0, 0, 3)));
      assert(last.height < first.height * 0.7);
    }
    if (shot === "deck") {
      assert(b.climate[3] === 7 && regimes.has("Atmo"));
      assert(first.height > 400 && last.height < 15);
    }
    if (shot === "clouds") {
      assert.equal(b.climate[3], 7);
      assert(trace.samples.every(s => s.height > 0 && s.height < 15));
      assert.equal(last.mode, "Skim");
    }
    if (shot === "ring") assert(first.plane > 0 && last.plane < 0, "Flight missed the ring plane");
    if (shot === "warp") {
      assert(trace.samples.some(s => s.warp === 1) && last.warp === 0);
      assert(first.fold === 0 && trace.samples.some(s => s.fold > 0.99) && last.fold === 0);
      assert.equal(b.climate[f.home[0]], 7);
      assert.equal(System.star_count[0], 2);
      assert.deepEqual([System.sx[0], System.sy[0], System.sz[0], f.home[0]], [2, 0, 0, 2]);
    }
    if (shot === "chart") assert(regimes.has("Galaxy Map") && first.center.join() !== last.center.join());
  }
  assert.equal(frame, film.shots.reduce((sum, [, frames]) => sum + frames, 0));
}

// Use the same synthesis and exact flight states as the cockpit. Schedule
// at the presentation times of the footage, including slow motion.
const sampleRate = 48000;
async function soundtrack(video, path, traces) {
  const { OfflineAudioContext } = await import("node-web-audio-api");
  const samples = traces.flatMap(trace => trace.samples);
  const duration = samples.length / fps;
  const ctx = new OfflineAudioContext(1, duration * sampleRate, sampleRate);
  let seed = 42;
  const sound = engine.createFlightSound(ctx, () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  });
  for (const [i, s] of samples.entries()) sound.update(s, i / fps, s.dna);
  const rendered = await ctx.startRendering();
  assert.equal(rendered.length, duration * sampleRate);
  const pcm = new Float32Array(rendered.length);
  rendered.copyFromChannel(pcm, 0);
  const peak = pcm.reduce((v, x) => Math.max(v, Math.abs(x)), 0);
  assert(peak > 0.005 && peak < 1, "Silent or clipped cockpit mix");
  execFileSync("ffmpeg", [
    "-y", "-v", "error", "-xerror", "-i", video,
    "-f", "f32le", "-ar", String(sampleRate), "-ac", "1", "-i", "pipe:0",
    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
    "-af", `volume=${Math.min(8, 0.72 / peak)},afade=t=out:st=${duration - 0.25}:d=0.25`,
    "-movflags", "+faststart", "-f", "mp4", path,
  ], { input: pcm });
}

function verify(path, number, traces) {
  const samples = traces.flatMap(trace => trace.samples);
  const count = samples.length;
  const seconds = count / fps;
  assert(samples.every((s, i) => !i || s.time > samples[i - 1].time), "Simulation time stopped or reset");
  for (const [i, s] of samples.entries()) {
    assert.equal(s.tick, (i + 1) * sim_ticks_per_frame, "Skipped simulation step at frame " + i);
    assert.equal(s.dt_ticks, sim_ticks_per_frame);
    if (i) assert.equal(Math.round((s.time - samples[i - 1].time) * hz), s.dt_ticks, "Flight clock drift at frame " + i);
  }
  const { frames, streams: [probe] } = JSON.parse(execFileSync("ffprobe", [
    "-v", "error", "-select_streams", "v:0", "-count_frames",
    "-show_entries", "frame=pts:stream=codec_name,width,height,pix_fmt,time_base,avg_frame_rate,r_frame_rate,nb_read_frames,duration",
    "-of", "json", path,
  ], { encoding: "utf8" }));
  assert.equal(probe.codec_name, "h264");
  assert.equal(probe.pix_fmt, "yuv420p");
  assert.equal(probe.width, width);
  assert.equal(probe.height, height);
  assert.equal(probe.avg_frame_rate, fps + "/1");
  assert.equal(probe.r_frame_rate, fps + "/1");
  assert.equal(Number(probe.nb_read_frames), count);
  assert.equal(Number(probe.duration), seconds);
  const [unit, scale] = probe.time_base.split("/").map(Number);
  assert.equal(frames.length, count);
  for (const [i, frame] of frames.entries()) {
    assert.equal(frame.pts * unit * fps, i * scale, "Uneven presentation time on frame " + i);
  }
  const { streams: [audio] } = JSON.parse(execFileSync("ffprobe", [
    "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name,sample_rate,duration",
    "-of", "json", path,
  ], { encoding: "utf8" }));
  assert.equal(audio.codec_name, "aac");
  assert.equal(Number(audio.sample_rate), sampleRate);
  assert.equal(Number(audio.duration), seconds);
  const bytes = execFileSync("ffmpeg", [
    "-v", "error", "-xerror", "-i", path, "-map", "0:a", "-f", "f32le", "pipe:1",
  ], { maxBuffer: 4 * (sampleRate * seconds + 1024) });
  const pcm = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
  assert(pcm.length >= sampleRate * seconds && pcm.length < sampleRate * seconds + 1024);
  audio.peak = pcm.reduce((v, x) => Math.max(v, Math.abs(x)), 0);
  assert(audio.peak > 0.04 && audio.peak < 1, "Silent or clipped AAC mix");
  // Decode every frame from the actual file, including B-frames. Record
  // luminance motion for review and reject frozen adjacent frames.
  const area = 160 * 90;
  const decoded = execFileSync("ffmpeg", [
    "-y", "-v", "error", "-xerror", "-i", path,
    "-filter_complex", "[0:v]split=3[measure][grid][small];" +
      "[measure]scale=160:90:flags=area,format=gray[luma];" +
      `[grid]scale=160:90:flags=area,tile=20x${Math.ceil(count / 20)}[all];` +
      `[small]select='not(mod(n,${Math.ceil(count / 20)}))',scale=384:216:flags=lanczos,tile=4x5[overview]`,
    "-map", "[all]", "-frames:v", "1", "-q:v", "2", join(review, number + "-all.jpg"),
    "-map", "[overview]", "-frames:v", "1", "-q:v", "2", join(review, number + "-overview.jpg"),
    "-map", "[luma]", "-f", "rawvideo", "pipe:1",
  ], { maxBuffer: area * (count + 1) });
  assert.equal(decoded.length, area * count);
  const deltas = [];
  for (let i = 1; i < count; i++) {
    const start = i * area;
    let delta = 0;
    for (let p = start; p < start + area; p++) delta += Math.abs(decoded[p] - decoded[p - area]);
    assert(delta > 0, "Frozen movie frame " + i);
    deltas.push(Number((delta / area).toFixed(5)));
  }
  const fastest = Math.max(...deltas);
  const peakFrame = deltas.indexOf(fastest) + 1;
  console.log("Max decoded luma change", fastest, "at frame", peakFrame);
  assert(fastest < 26, "Abrupt decoded change at frame " + peakFrame);
  for (const trace of traces) {
    for (const frame of trace.coronaCrossings ?? []) {
      // At ingress or egress the projected shell must not flash away.
      const jump = Math.max(...deltas.slice(frame - 2, frame + 1));
      assert(jump < 16, "Corona discontinuity near frame " + frame);
    }
  }
  return { ...probe, audio, bytes: statSync(path).size, peakFrame, fastest, deltas };
}

async function render(film) {
  const name = film.name + ".mp4";
  // Keep the last verified movie intact if flight or encoding fails.
  const path = join(dir, name + "." + process.pid + ".part");
  const video = path + ".video";
  console.log("Rendering", name);
  const encoder = spawn("ffmpeg", [
    "-y", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgba",
    "-video_size", width + "x" + height, "-framerate", String(fps), "-i", "pipe:0",
    "-an", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
    "-c:v", "libx264", "-preset", "fast", "-crf", "15",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    "-f", "mp4", video,
  ], { stdio: ["pipe", "ignore", "inherit"] });
  const traces = [];
  const closed = once(encoder, "close");
  try {
    const [[code]] = await Promise.all([closed, pipeline(frames(film, traces), encoder.stdin)]);
    assert.equal(code, 0, "FFmpeg failed for " + name);
    await soundtrack(video, path, traces);
    const info = verify(path, films.indexOf(film) + 1, traces);
    renameSync(path, join(dir, name));
    report.films.push({ name, ...info, traces });
    console.log(name, info.nb_read_frames, "frames", info.avg_frame_rate, "fps", info.duration, "s", info.bytes, "bytes");
  } catch (error) {
    encoder.kill();
    await Promise.allSettled([closed]);
    rmSync(path, { force: true });
    throw error;
  } finally {
    rmSync(video, { force: true });
  }
}

try {
  if (timing) {
    for (const [w, h] of [[1600, 900], [3456, 2234]]) {
      dawn.resize(w, h);
      for (const film of selected) {
        for (const { shot, length, advance } of flight(film)) {
          // Submit the game's view once per pose. The chart dissolve,
          // video encoder and ring readbacks belong to capture only.
          const row = await measureFrames(dawn, shot, length, i => {
            const { step, restore } = advance(i);
            show.frame(dawn.view, step);
            restore();
          }, 4);
          report.timing.push(row);
          console.log(row.size, shot, length, "frames, GPU p95", row.gpuP95Ms, "ms, scene", row.passP95Ms.scene,
            "ms, worst 90-frame scene p95", row.worstScene90P95Ms, "ms");
        }
      }
    }
  } else {
    for (const film of selected) await render(film);
  }
} finally {
  report.leaks = await dawn.close();
  console.log("leaks", report.leaks, "uncaptured", gpuErrors.length);
}
assert.equal(gpuErrors.length, 0);
assert.equal(report.leaks.liveTextures, 0);
assert.equal(report.leaks.liveBuffers, 0);
assert.equal(report.leaks.msaaStoreViolations, 0);
if (timing) {
  if (selected.length === films.length) {
    writeFileSync(join(dir, "timing.json"), JSON.stringify(report, null, 2) + "\n");
  }
  assert.deepEqual(report.timing.flatMap(row => row.failures), []);
} else if (selected.length === films.length) {
  // One row per flight. Sample the actual encodes at the flybys rather
  // than treating unequal legs as equal slices of the running time.
  const rows = [
    [0, 342, 684, 1076, 1625],
    [18, 235, 402, 825, 1001],
    [0, 32, 357, 577, 1375],
    [99, 520, 1219, 2080, 3698],
    [0, 126, 261, 407, 569],
  ];
  const strips = rows.map((frames, i) => {
    const choose = frames.map(n => "eq(n," + n + ")").join("+");
    return `[${i}:v]select='${choose}',scale=448:252:flags=lanczos,tile=5x1[row${i}]`;
  });
  const stack = rows.map((_, i) => "[row" + i + "]").join("") + "vstack=inputs=" + rows.length;
  execFileSync("ffmpeg", [
    "-v", "error", "-y", "-xerror", ...report.films.flatMap(({ name }) => ["-i", join(dir, name)]),
    "-filter_complex", [...strips, stack].join(";"), "-frames:v", "1", "-q:v", "2", join(dir, "storyboard.jpg"),
  ]);
  writeFileSync(join(dir, "report.json"), JSON.stringify(report, null, 2) + "\n");
}
