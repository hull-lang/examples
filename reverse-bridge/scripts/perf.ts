import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";

// Executed by hull-vite inside the production page. Wait for async WebGPU
// startup before touching controls. Early clicks can miss the event handlers.
async function setup(challenge: boolean) {
  function node(id: string) {
    const el = document.getElementById(id);
    if (!el) throw Error("Missing control " + id);
    return el;
  }
  const text = (id: string) => node(id).textContent ?? "";
  const number = (id: string) => Number(text(id).replaceAll(",", ""));
  const on = (id: string) => node(id).getAttribute("aria-pressed") === "true";
  while (node("hud").hidden) {
    if (text("loading").includes("Could not start")) throw Error(text("loading"));
    await new Promise(requestAnimationFrame);
  }
  const began = performance.now();
  node("reset").click();
  if (challenge) {
    for (const id of ["steel", "cables"]) node(id).click();
    const budget = node("budget");
    if (!(budget instanceof HTMLInputElement)) throw Error("No budget control");
    budget.value = "11";
    budget.dispatchEvent(new Event("input"));
  }
  if (node("strict").getAttribute("aria-checked") !== "false" || on("steel") === challenge
      || on("cables") === challenge || !on("timber") || !on("scout")
      || text("gap-value") !== "26 m" || text("rise-value") !== "+1 m"
      || text("budget-value") !== (challenge ? "$11k" : "Unlimited")
      || node("golf").getAttribute("aria-checked") !== "true") throw Error("Unexpected challenge settings");

  const stats = node("batch-size").dataset;
  function current() {
    const price = node("cost").title.split(" ")[0] ?? "";
    return {
      ms: Math.round(performance.now() - began),
      tested: number("tested"), throughput: number("throughput"),
      cost: Number(price.replace(/[$,]/g, "")), beams: number("beams"),
      best: text("best"), verdict: node("success").hidden ? text("state") : text("verdict"),
      certified: stats.verdict, shown: Math.ceil(Number(stats.displayPrice)), pieces: Number(stats.pieces),
      edits: Number(stats.edits), swaps: Number(stats.swaps),
    };
  }
  type Sample = ReturnType<typeof current>;
  let first: Sample | undefined, finish: Sample | undefined, start: Sample | undefined;
  let last = 0;
  let maxUpload = 0, upload = 0, rounds = 0;
  const checkpoints: Sample[] = [];
  const sample = () => {
    const now = current();
    if (now.tested > last) {
      last = now.tested;
      maxUpload = Math.max(maxUpload, Number(stats.upload ?? 0));
      upload += Number(stats.upload ?? 0);
      rounds++;
      if (now.swaps !== checkpoints.at(-1)?.swaps) checkpoints.push(now);
      if (now.best === "100%" && (!challenge || now.cost <= 11000)
          && (!now.certified || now.certified === "4")) first ??= now;
    }
    if (!node("success").hidden) finish ??= now;
    return now;
  };
  const observer = new MutationObserver(sample);
  observer.observe(node("tested"), { childList: true });
  observer.observe(node("success"), { attributes: true, attributeFilter: ["hidden"] });
  Object.assign(window, {
    __hullPerf() {
      const now = sample();
      start ??= now;
      const soakMs = now.ms - start.ms, soakTested = now.tested - start.tested;
      return {
        ...now, challenge, readyMs: Math.round(began), first, finish, checkpoints,
        soakMs, soakTested, soakPerSecond: Math.round(1000 * soakTested / soakMs),
        overallPerSecond: Math.round(1000 * now.tested / now.ms),
        maxUpload, meanUpload: Math.round(upload / rounds), worker: { ...stats },
      };
    },
  });
}

function measure(mode: "default" | "any") {
  const run = spawnSync("bunx", [
    "hull-vite", "perf", "dist", "--budget-ms", "8.33", "--warmup-sec", "0.5", "--soak-sec", "5",
    "--json", "--setup-js", `(${setup.toString()})(${mode === "any"})`,
  ], { encoding: "utf8", stdio: ["ignore", "pipe", "inherit"] });
  if (run.error) throw run.error;
  writeFileSync(`.vqa/perf-${mode}.json`, run.stdout);
  console.log(run.stdout);
  assert.equal(run.status, 0, "hull-vite perf gate failed");
  const { ok, appPerf: perf } = JSON.parse(run.stdout);
  assert(ok && perf && perf.worker.backend === "worker");
  assert(perf.tested > 0 && perf.soakPerSecond > 0 && perf.edits > perf.swaps);
  assert(perf.first && perf.first.shown === perf.first.cost && perf.first.certified === "4");
  if (mode === "any") assert(perf.first.cost <= 11000 && perf.first.pieces <= 12);
}

const target = process.argv[2] ?? "both";
assert(["both", "default", "any"].includes(target), "Expected default, any or both");
mkdirSync(".vqa", { recursive: true });
// Collect both traces in a single pass even if the first misses its budget.
const failures: Error[] = [];
for (const mode of ["default", "any"] as const) {
  if (target !== "both" && mode !== target) continue;
  try {
    measure(mode);
  } catch (cause) {
    failures.push(new Error(`Chrome perf failed for ${mode}`, { cause }));
  }
}
if (failures.length) throw new AggregateError(failures, "Chrome performance gates failed");
