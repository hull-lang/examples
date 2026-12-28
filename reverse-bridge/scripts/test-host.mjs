// Exercise the shipped JavaScript and Wasm against a DOM and native Dawn.
// The canvas surface, frame clock and local asset delivery stand in for a tab.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { Window } from "happy-dom";
import { audioProbe } from "./probe-audio.mjs";
import { create, globals } from "webgpu";

const win = new Window({
  url: "https://gorge.local/", width: 1408, height: 840, settings: { disableErrorCapturing: true },
});
const doc = win.document;
doc.write(await readFile("dist/index.html", "utf8"));
const entry = doc.querySelector("script[type=module]").getAttribute("src").replace(/^\.\//, "/");
const get = (id) => {
  const el = doc.getElementById(id);
  assert(el, "Missing " + id);
  return el;
};
const canvas = get("game-canvas");
const assets = new Set();
const errors = [];
const frames = new Map();
const ready = Promise.withResolvers();
let device, surface, config, frame = 0, clock = 0;
const sound = audioProbe(() => clock / 1000);
Object.assign(globalThis, globals, {
  AudioContext: sound.AudioContext,
  window: win, document: doc, location: win.location,
  MutationObserver: win.MutationObserver, HTMLButtonElement: win.HTMLButtonElement,
  HTMLSelectElement: win.HTMLSelectElement, HTMLCanvasElement: win.HTMLCanvasElement,
  async fetch(request) {
    const raw = typeof request === "string" ? request : request.href ?? request.url;
    const url = new URL(raw, win.location);
    const assetPath = url.protocol === "file:" ? url.pathname.slice(url.pathname.indexOf("/assets/")) : url.pathname;
    assert.match(assetPath, /^\/assets\/[\w.-]+\.(wasm|glb)$/);
    assets.add(assetPath);
    const bytes = await readFile("dist" + assetPath);
    const type = assetPath.endsWith(".wasm") ? "application/wasm" : "model/gltf-binary";
    return new Response(bytes, { headers: { "Content-Type": type } });
  },
  requestAnimationFrame(callback) {
    frames.set(++frame, callback);
    ready.resolve();
    return frame;
  },
  cancelAnimationFrame(id) { frames.delete(id); },
});
Object.defineProperty(globalThis.navigator, "gpu", { value: create([]) });
Object.defineProperties(canvas, {
  clientWidth: { get: () => win.innerWidth },
  clientHeight: { get: () => win.innerHeight },
});
canvas.getBoundingClientRect = () => new win.DOMRect(0, 0, win.innerWidth, win.innerHeight);
canvas.getContext = (kind) => {
  assert.equal(kind, "webgpu");
  return {
    configure(options) {
      device = options.device;
      config = options;
      device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
    },
    getCurrentTexture() {
      if (!surface || surface.width !== canvas.width || surface.height !== canvas.height) {
        surface?.destroy();
        surface = device.createTexture({
          size: [canvas.width, canvas.height], format: config.format, viewFormats: config.viewFormats,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
      }
      return surface;
    },
    unconfigure() { surface?.destroy(); },
  };
};
function advance(count = 1, dt = 1 / 60) {
  for (let i = 0; i < count; i++) {
    assert.equal(frames.size, 1, get("loading").textContent);
    const [id, cb] = frames.entries().next().value;
    frames.delete(id);
    clock += 1000 * dt;
    cb(clock);
    assert.equal(get("loading").hidden, true, get("loading").textContent);
  }
}
function pointer(type, x, y, button = 0) {
  canvas.dispatchEvent(new win.PointerEvent(type, {
    clientX: x, clientY: y, pointerId: 1, pointerType: "mouse", button, bubbles: true,
  }));
}
function tap(x, y, button = 0) {
  pointer("pointerdown", x, y, button);
  pointer("pointerup", x, y, button);
}
function key(code) {
  for (const event of ["keydown", "keyup"]) win.dispatchEvent(new win.KeyboardEvent(event, { code }));
}
function selected(id) {
  return get(id).getAttribute("aria-pressed") === "true";
}
function slide(id, value) {
  get(id).value = String(value);
  get(id).dispatchEvent(new win.Event("input"));
}
const value = id => Number(get(id).textContent.replaceAll(",", ""));
async function awaitTrials(target) {
  // The GPU runs on native wall time. Let command completions advance
  // without advancing the fake playback clock between draws.
  while (value("tested") < target) {
    for (let i = 0; i < 8; i++) {
      await device.queue.onSubmittedWorkDone();
      await new Promise(resolve => setImmediate(resolve));
    }
    advance(1, 0);
  }
  assert.equal(value("tested") % 960, 0);
  assert.equal(value("generation"), value("tested") / 960);
}
const observer = new win.MutationObserver(() => {
  if (!get("loading").hidden) ready.reject(Error(get("loading").textContent));
});
observer.observe(get("loading"), { childList: true });
try {
  await import("../dist" + entry);
  await ready.promise;
  clock = performance.now();
  advance();
  assert.equal(assets.size, 7);
  assert(assets.has("/assets/dumper.glb") && assets.has("/assets/titan.glb"));
  assert(assets.has("/assets/river_pillar.glb"));
  assert.equal(get("hud").hidden, false);
  assert.equal(get("generation").textContent, "01");
  assert.equal(get("pin-count").textContent, "2/8");
  assert.equal(get("strict").getAttribute("aria-checked"), "false");
  assert.equal(get("golf").getAttribute("aria-checked"), "true");
  assert.equal(get("batch-size").textContent, "GPU · 960");
  assert.equal(get("batch-size").dataset.backend, "local");
  assert.match(get("batch-size").dataset.tuning, /test_bridges/);
  assert.equal(get("weights").childElementCount, 476);
  assert.equal(get("population").childElementCount, 16);
  const genes = get("weights").innerHTML;
  win.dispatchEvent(new win.KeyboardEvent("keydown", { code: "KeyH" }));
  assert.equal(get("hud").hidden, true);
  win.dispatchEvent(new win.KeyboardEvent("keyup", { code: "KeyH" }));
  win.dispatchEvent(new win.KeyboardEvent("keydown", { code: "Escape" }));
  assert.equal(get("hud").hidden, false);
  win.dispatchEvent(new win.KeyboardEvent("keyup", { code: "Escape" }));

  get("pause").click();
  advance(2);
  assert.equal(get("state").textContent, "Paused");
  get("strict").click();
  assert.equal(get("strict").getAttribute("aria-checked"), "true");
  get("strict").click();
  assert.equal(get("strict").getAttribute("aria-checked"), "false");
  for (const subject of ["Strict", "Cost Golf", "Pillars", "Materials", "Budget", "16×"]) {
    assert(get("guide").textContent.includes(subject));
  }
  get("pins").click();
  tap(300, 480);
  assert.equal(get("pin-count").textContent, "1/8");
  tap(296, 460);
  assert.equal(get("pin-count").textContent, "2/8");
  pointer("pointerdown", 296, 460);
  pointer("pointermove", 296, 536);
  pointer("pointerup", 296, 536);
  assert.equal(get("pin-count").textContent, "2/8");
  tap(296, 536);
  assert.equal(get("pin-count").textContent, "1/8");
  // Let the edit camera settle, then exercise upper tiebacks and pier grabs.
  advance(2, 0.5);
  tap(278, 285);
  tap(1183, 290);
  assert.equal(get("pin-count").textContent, "3/8");
  tap(278, 285, 2);
  assert.equal(get("pin-count").textContent, "2/8");
  key("KeyB");
  assert(selected("pillars") && !selected("pins"));
  tap(688, 515);
  assert.equal(get("pillar-count").textContent, "1/3");
  pointer("pointerdown", 688, 515);
  pointer("pointermove", 596, 553);
  advance();
  const coordinates = /Pillar.*X (-?[\d.]+) m.*Y (-?[\d.]+) m/.exec(get("hint").textContent);
  assert(coordinates && Math.abs(Number(coordinates[1]) + 3) <= 0.02 && Math.abs(Number(coordinates[2]) + 4) <= 0.02,
    "Cap missed the target by more than two centimetres");
  pointer("pointerup", 596, 553);
  // A new pier starts to the right of the first. Drag on the same press.
  pointer("pointerdown", 812, 540);
  pointer("pointermove", 886, 514);
  advance();
  assert(Number(/Pillar.*X (-?[\d.]+) m/.exec(get("hint").textContent)?.[1]) > 4);
  pointer("pointerup", 886, 514);
  tap(420, 510);
  assert.equal(get("pillar-count").textContent, "3/3");
  tap(1010, 540);
  assert.equal(get("pillar-count").textContent, "3/3");
  tap(596, 553);
  assert.equal(get("pillar-count").textContent, "2/3");
  tap(420, 510, 2);
  assert.equal(get("pillar-count").textContent, "1/3");
  pointer("pointermove", 886, 514);
  key("Delete");
  assert.equal(get("pillar-count").textContent, "0/3");
  get("clear").click();
  assert.equal(get("pin-count").textContent, "0/8");
  get("restore").click();
  assert.equal(get("pin-count").textContent, "2/8");
  key("Escape");
  assert(!selected("pillars"));
  for (const id of ["steel", "timber", "cables"]) {
    assert(selected(id));
    get(id).click();
    assert(!selected(id));
  }
  advance();
  assert.match(get("hint").textContent, /Deck only/);
  get("timber").click();
  get("cap").click();
  assert.equal(get("cap").getAttribute("aria-checked"), "true");
  slide("budget", 8);
  assert(get("less").disabled && !get("more").disabled);
  for (let n = 0; n < 3; n++) get("more").click();
  assert.equal(get("budget-value").textContent, "$11k");
  assert.equal(get("budget").value, "11");
  slide("budget", 200);
  assert(!get("less").disabled && get("more").disabled);
  slide("budget", 18);
  get("less").click();
  assert.equal(get("budget-value").textContent, "$17k");
  get("more").click();
  advance();
  assert.equal(get("budget-value").textContent, "$18k");
  assert.match(get("cost").textContent, /\$[\d.]+k \/ \$18k/);
  assert(get("cost").closest("section").classList.contains("over"));
  assert.equal(get("spent").style.transform, "scaleX(1)");
  get("cap").click();
  advance();
  assert.equal(get("budget-value").textContent, "Unlimited");
  assert(get("less").disabled && get("more").disabled);
  assert(!get("cost").closest("section").classList.contains("over"));
  for (const id of ["dumper", "titan", "scout", "heavy"]) {
    get(id).click();
    advance();
    assert(selected(id));
    assert.equal(win.document.querySelectorAll('.cars [aria-pressed="true"]').length, 1);
  }
  for (const [id, value] of [["gap", 34], ["rise", -3.5]]) {
    get(id).value = String(value);
    get(id).dispatchEvent(new win.Event("input"));
    assert.equal(get(id + "-value").textContent, value + " m");
  }
  get("mutate").click();
  advance();
  assert.equal(get("generation").textContent, "02");
  assert.notEqual(get("weights").innerHTML, genes);
  get("retrain").click();
  advance();
  assert.equal(get("generation").textContent, "01");
  assert.equal(get("gap").value, "34");
  slide("gap", 72);
  assert.equal(get("gap-value").textContent, "72 m");
  slide("budget", 17);
  advance();
  assert.doesNotMatch(get("hint").textContent, /The deck alone/);
  get("strict").click();
  advance();
  assert.match(get("hint").textContent, /The deck alone costs at least \$17,/);
  get("cap").click();
  for (const [i, width] of [26, 30, 38, 42, 60, 70].entries()) {
    get("preset").selectedIndex = i;
    get("preset").dispatchEvent(new win.Event("change"));
    advance();
    assert.equal(get("gap").value, String(width));
    assert.equal(get("pillar-count").textContent, i === 4 ? "3/3" : i === 5 ? "2/3" : "0/3");
    if (i === 3) assert.equal(get("pin-count").textContent, "0/8");
  }
  assert.equal(get("preset-title").textContent, "Mega Canyon");
  get("clear").click();
  assert.equal(get("pillar-count").textContent, "0/3");
  get("restore").click();
  assert.equal(get("pillar-count").textContent, "2/3");
  assert.equal(get("preset-title").textContent, "Mega Canyon");
  assert(!selected("steel") && !selected("cables"));
  get("reset").click();
  advance();
  assert.equal(get("weights").innerHTML, genes);
  assert.equal(get("gap").value, "26");
  assert.equal(get("scout").getAttribute("aria-pressed"), "true");
  console.log("Passed production asset loading, pin picking, drag, load, sliders, presets and training controls");

  assert(selected("steel") && selected("timber") && selected("cables"));
  for (const [i, speed] of [1, 2, 4, 8, 16].entries()) {
    key("Digit" + (i + 1));
    assert(selected("speed-" + speed));
    assert.equal(get("speed").querySelectorAll('[aria-pressed="true"]').length, 1);
  }
  for (const id of ["gap", "budget", "preset"]) {
    get(id).focus();
    key("Digit1");
    assert(selected("speed-16"));
  }
  get("help").click();
  assert(get("guide").open);
  key("Digit1");
  assert(selected("speed-16"));
  get("guide").close();
  canvas.focus();
  key("Slash");
  assert(get("guide").open);
  key("Numpad2");
  assert(selected("speed-16"));
  get("guide").close();
  canvas.focus();
  get("reset").click();
  assert(selected("speed-1"));
  get("strict").click();
  get("speed-4").click();
  assert(selected("speed-4"));
  get("golf").click();
  assert.equal(get("golf").getAttribute("aria-checked"), "false");
  clock = performance.now();
  advance(1, 0);
  assert.equal(value("tested"), 0, "Stale pre-reset scores were published");
  await awaitTrials(960);
  assert.equal(value("tested"), 960);
  assert.equal(value("throughput"), 0);
  assert.equal(get("crossing").textContent, "0%");
  assert.equal(value("beams"), 21);
  // The first certified GPU champion finishes at tick 284.
  advance(18, 1 / 16);
  assert(get("success").hidden, "4× ran too fast");
  advance(1, 1 / 16);
  assert.equal(get("generation").textContent, "01");
  assert.equal(get("crossing").textContent, "100%");
  assert.equal(get("state").textContent, "Crossed");
  assert.equal(get("success").hidden, false);
  assert.equal(get("best").textContent, "100%");
  assert.equal(get("population").firstElementChild.dataset.state, "crossed");
  assert.equal(get("population").firstElementChild.style.height, "100%");
  assert(get("population").querySelector('[data-state="failed"]'));
  assert.equal(get("verdict").textContent, "Bridge holds");
  assert.equal(value("tested"), 960);
  get("replay").click();
  advance();
  assert.equal(get("success").hidden, true);
  win.dispatchEvent(new win.KeyboardEvent("keydown", { code: "Space" }));
  advance();
  assert.equal(get("state").textContent, "Paused");
  win.dispatchEvent(new win.KeyboardEvent("keyup", { code: "Space" }));
  get("replay").click();
  key("Digit5");
  assert(selected("speed-16"));
  clock = performance.now();
  advance(17);
  assert(get("success").hidden, "16× ran too fast");
  advance();
  assert.equal(get("success").hidden, false, "16× missed tick 284 on frame 18");
  assert.equal(value("tested"), 960);
  get("golf").click();
  advance();
  await awaitTrials(1920);
  assert(value("throughput") > 0, "No measured rate while optimizing a solved bridge");
  assert.equal(get("success").hidden, false);
  get("reset").click();
  key("Digit5");
  clock = performance.now();
  get("sound").click();
  assert(selected("sound"));
  // Interrupt a running batch, destroy the old steel truss and let it fall.
  advance();
  get("steel").click();
  get("cables").click();
  slide("budget", 11);
  assert(get("strict").getAttribute("aria-checked") === "false" && !selected("steel") && !selected("cables") && selected("timber"));
  advance(19);
  assert.equal(value("tested"), 0);
  sound.check();
  await awaitTrials(960);
  assert.equal(value("tested"), 960, "The cancelled default batch slipped through");
  advance(4);
  assert(get("cost").closest("section").classList.contains("over"));
  assert.equal(value("beams"), 43);
  assert.equal(get("success").hidden, true);
  await awaitTrials(960 * 11);
  assert(value("throughput") > 0);
  assert.equal(value("beams"), 10);
  assert.match(get("cost").textContent, /^\$10,\d{3} \/ \$11k$/);
  assert(!get("cost").closest("section").classList.contains("over"));
  assert.equal(get("best").textContent, "100%");
  advance(22);
  assert.equal(get("success").hidden, false);
  assert.equal(get("verdict").textContent, "Far bank reached");
  assert.match(get("result").textContent, /10 pieces/);
  const price = () => Number(get("balance").getAttribute("aria-valuenow"));
  const before = price();
  await awaitTrials(960 * 22);
  assert(price() < before, "Cost Golf stopped improving at the first crossing");
  const diagnostics = get("batch-size").dataset;
  assert(Number(diagnostics.edits) > Number(diagnostics.swaps));
  assert.equal(Number(diagnostics.price), price());
  assert(Number(diagnostics.displayPrice) >= price());
  assert((get("curve").getAttribute("d") ?? "").length > 200);
  get("golf").click();
  advance(24);
  assert.equal(value("throughput"), 0);
  assert.equal(get("state").textContent, "Crossed");
  const held = value("tested");
  await device.queue.onSubmittedWorkDone();
  advance();
  assert.equal(value("tested"), held);
  get("golf").click();
  advance();
  await awaitTrials(held + 960);
  assert(value("throughput") > 0);
  console.log("Production Any% timber, cap $11k", { tested: value("tested"), price: price(), pieces: value("beams") });
  // The old solver trimmed dollars off a wreck at 4% on this preset.
  get("reset").click();
  get("preset").selectedIndex = 3;
  get("preset").dispatchEvent(new win.Event("change"));
  get("strict").click();
  get("steel").click();
  get("cables").click();
  advance(1, 0);
  assert.equal(get("preset-title").textContent, "No-Pier Span");
  assert(selected("heavy") && selected("timber") && !selected("steel") && !selected("cables"));
  await awaitTrials(960 * 3);
  assert(parseInt(get("best").textContent) > 4, "No-Pier Span stuck on its first bay");
  assert.doesNotMatch(get("hint").textContent + get("result").textContent, /saved/);
  assert(get("cut").hidden);
  get("titan").click();
  advance(1, 0);
  await awaitTrials(960 * 15);
  assert.equal(get("hint").hidden, false);
  assert.match(get("hint").textContent, /Timber.*Steel.*Cables.*pillar/);
  assert(get("cut").hidden && get("success").hidden);
  assert.doesNotMatch(get("hint").textContent + get("result").textContent, /saved/);
  get("steel").click();
  get("cables").click();
  advance(1, 0);
  await awaitTrials(960);
  assert.equal(get("best").textContent, "100%");
  assert.doesNotMatch(get("hint").textContent, /struggling/);
  console.log("Passed failed-search hints, no savings on wrecks and Titan recovery");
  win.happyDOM.setWindowSize({ width: 390, height: 844 });
  advance();
  assert.equal(surface.width, 390);
  assert.equal(surface.height, 844);
  assert(get("materials").hidden && !get("settings").hidden);
  get("fold-materials").click();
  assert(!get("materials").hidden && get("settings").hidden);
  get("fold").click();
  assert(get("materials").hidden && !get("settings").hidden);
  win.happyDOM.setWindowSize({ width: 768, height: 320 });
  advance();
  assert(get("materials").hidden && get("settings").hidden);
  key("KeyP");
  assert(!get("settings").hidden && selected("pins"));
  key("Escape");
  win.happyDOM.setWindowSize({ width: 1408, height: 840 });
  advance();
  assert(!get("materials").hidden && !get("settings").hidden);
  await device.queue.onSubmittedWorkDone();
  assert.deepEqual(errors, []);
  const guard = globalThis.__hullGpuLeakGuard;
  win.dispatchEvent(new win.PageTransitionEvent("pagehide", { persisted: false }));
  assert.equal(frames.size, 0);
  const stats = guard.getStats();
  assert.equal(stats.liveBuffers, 0);
  assert.equal(stats.liveTextures, 0);
  assert.equal(stats.msaaStoreViolations, 0);
  console.log("Passed 4× and 16× solve, focus guards, fitness, replay, keyboard, resize and teardown", stats);
} finally {
  observer.disconnect();
  surface?.destroy();
  device?.destroy();
  await win.happyDOM.close();
}
