// Bind all the stills, movies and measurements to the same build.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { buildEngine, out, root } from "./load-engine.mjs";
import { writeScene } from "./assemble-scene-wgsl.mjs";

const digest = path => createHash("sha256").update(readFileSync(path)).digest("hex");
function fingerprint() {
  const paths = ["package.json", "bun.lock", ".config.hull", "vite.config.ts", "tsconfig.json"];
  for (const dir of ["src", "scripts", "public"]) {
    for (const file of readdirSync(join(root, dir), { recursive: true })) {
      const relative = join(dir, file);
      if (statSync(join(root, relative)).isFile()) paths.push(relative);
    }
  }
  return Object.fromEntries(paths.sort().map(file => [file, digest(join(root, file))]));
}

writeScene();
const sources = fingerprint();
const engine = await buildEngine();
const started = Date.now();
const captureId = new Date(started).toISOString();
const env = { ...process.env, UNIVERSE_CAPTURE: captureId, UNIVERSE_ENGINE: engine };
const compiled = () => Object.fromEntries(readdirSync(engine).sort().map(file => [file, digest(join(engine, file))]));
const build = compiled();
const read = name => JSON.parse(readFileSync(join(out, name), "utf8"));
console.log("Capturing", captureId, build);
assert.deepEqual(fingerprint(), sources, "Source changed during build");
// A completed capture keeps its measurements even on a timing failure.
// A stale or incomplete report aborts the pass before the next capture.
const status = {};
for (const [command, report] of [["qa", "report.json"], ["qa:movies", "movies/report.json"]]) {
  const result = spawnSync("bun", ["run", command], { cwd: root, stdio: "inherit", env });
  if (result.error) throw result.error;
  assert.equal(result.signal, null);
  assert.equal(read(report).captureId, captureId);
  status[command] = result.status;
  assert.deepEqual(fingerprint(), sources, "Source changed during " + command);
  assert.deepEqual(compiled(), build, "Build changed during " + command);
}
const stills = read("report.json");
const movies = read("movies/report.json");
assert.equal(stills.shots.length, 48);
assert.deepEqual(stills.motion.map(s => s.shot), stills.shots.map(s => s.name));
assert.equal(stills.timing.length, 2 * stills.shots.length);
for (const size of ["1600x900", "3456x2234"]) {
  assert.deepEqual(stills.timing.filter(s => s.size === size).map(s => s.shot), stills.shots.map(s => s.name));
}
assert.equal(stills.shots.filter(s => s.strafe).length, 6);
assert.equal(stills.pacing.rows.length, 7);
assert.equal(movies.films.length, 5);
const files = [
  "report.json", "contact-sheet.png", "giant-diversity.png", "cloud-descent.png", "movies/report.json", "movies/storyboard.jpg",
  ...stills.shots.map(s => s.name + ".png"),
  ...stills.shots.filter(s => s.strafe).map(s => s.name + "-held.png"),
  ...movies.films.flatMap(({ name }, i) => [
    "movies/" + name, "movies/review/" + (i + 1) + "-overview.jpg", "movies/review/" + (i + 1) + "-all.jpg",
  ]),
];
const artifacts = Object.fromEntries(files.map(file => {
  const path = join(out, file);
  const stat = statSync(path);
  assert(stat.mtimeMs >= started && stat.size > 0, "Stale artifact " + file);
  return [file, { bytes: stat.size, sha256: digest(path) }];
}));
const pass = { captureId, finished: new Date().toISOString(), status, sources, build, artifacts };
writeFileSync(join(out, "pass.json"), JSON.stringify(pass, null, 2) + "\n");
console.log("Hashed", files.length, "artifacts in capture", captureId, status);
assert.deepEqual(status, { qa: 0, "qa:movies": 0 });
assert.deepEqual(stills.gateFailures, []);
