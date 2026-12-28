// Run the actual minified Pages entry. The QA library exports more metadata
// than Vite retains in a deployed build. Only the DOM and swapchain are mocks.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync } from "node:fs";
import { setImmediate as next } from "node:timers/promises";
import { JSDOM } from "jsdom";
import { loadEngine } from "./load-engine.mjs";

const { encodeAddress, readPoseAddress } = await loadEngine();
import { OfflineAudioContext } from "node-web-audio-api";
import { create, globals } from "webgpu";

const base = new URL("../dist/public/", import.meta.url);
const { window } = new JSDOM(readFileSync(new URL("index.html", base), "utf8"), {
  url: "http://localhost/universe/" + encodeAddress(-17, 10, -7, 0),
  pretendToBeVisual: true,
});
const { document, HTMLCanvasElement, location } = window;
// Route the live sound graph to PCM without opening an audio device.
let audio;
window.AudioContext = class extends OfflineAudioContext {
  constructor() {
    super(1, 24000, 24000);
    audio = this;
  }
  get state() { return super.state === "suspended" ? "running" : super.state; }
};
const query = (selector) => document.querySelector(selector);
const app = new URL(query('script[type="module"]').getAttribute("src"), base);
assert(app.href.startsWith(base.href));
const requests = [];
let submitted = 0;
let link, callback, device, target, observer;
let screenshots = 0;
const downloads = [];
let start = Promise.withResolvers();
const errors = [];
const log = console.error;
console.error = (label, error, ...rest) => {
  if (label !== "Universe" || error?.reason !== "destroyed") log(label, error, ...rest);
  errors.push(error);
  start.reject(error);
};
document.hasFocus = () => true;
Object.defineProperties(navigator, {
  gpu: { value: create([]), configurable: true },
  clipboard: { value: { writeText: async (uri) => { link = uri; } } },
});
Object.assign(globalThis, globals, { window, document, location,
  requestAnimationFrame(fn) {
    callback = fn;
    start.resolve();
    return 1;
  },
  cancelAnimationFrame() { callback = undefined; },
  ResizeObserver: class {
    constructor(fn) { observer = fn; }
    observe() {}
    disconnect() { observer = undefined; }
  },
  async fetch(url) {
    const file = new URL(url, base);
    assert(file.href.startsWith(base.href));
    requests.push(file.pathname);
    const mime = file.pathname.endsWith(".wasm") ? "application/wasm" : "application/octet-stream";
    return new Response(readFileSync(file), { headers: { "Content-Type": mime } });
  },
});
for (const key of ["history", "Node", "Text", "Comment", "Element", "HTMLElement",
  "HTMLButtonElement", "HTMLInputElement", "SVGElement", "HTMLCanvasElement", "AbortController", "AbortSignal"]) {
  globalThis[key] = window[key];
}

let width = 700, height = 394, dpr = 1;
Object.defineProperties(HTMLCanvasElement.prototype, {
  clientWidth: { get: () => width },
  clientHeight: { get: () => height },
});
HTMLCanvasElement.prototype.toBlob = function (cb, type) {
  screenshots++;
  cb(new Blob([new Uint8Array([137, 80, 78, 71])], { type: type ?? "image/png" }));
};
window.HTMLAnchorElement.prototype.click = function () {
  downloads.push(this.download);
};
window.URL.createObjectURL = () => "blob:universe-test";
window.URL.revokeObjectURL = () => {};
HTMLCanvasElement.prototype.getContext = function (name) {
  assert.equal(name, "webgpu");
  let format;
  return {
    configure(options) {
      device = options.device;
      format = options.format;
    },
    unconfigure() {
      target?.destroy();
      target = undefined;
    },
    getCurrentTexture: () => {
      submitted++;
      if (target?.width !== this.width || target.height !== this.height) {
        target?.destroy();
        target = device.createTexture({
          size: [this.width, this.height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
      }
      return target;
    },
  };
};

// Observe the actual indirect draws submitted by the minified build.
const passes = GPURenderPassEncoder.prototype;
const { setPipeline, drawIndexedIndirect } = passes;
const { writeBuffer } = GPUQueue.prototype;
const current = new WeakMap();
const draws = [];
passes.setPipeline = function (pipeline) {
  current.set(this, pipeline.label);
  return setPipeline.call(this, pipeline);
};
passes.drawIndexedIndirect = function (buffer, offset) {
  assert.equal(buffer.label, "surface draws");
  draws.push([current.get(this), offset]);
  return drawIndexedIndirect.call(this, buffer, offset);
};

const realTime = performance.now.bind(performance);
let tick;
async function render(ms = 120) {
  tick += ms;
  draws.length = 0;
  callback(tick);
  await device.queue.onSubmittedWorkDone();
  await next();
  assert.deepEqual(errors, []);
  assert.equal(target.width, width * dpr);
  assert.equal(target.height, height * dpr);
  assert(query(".hud"));
}

try {
  await import(app.href);
  assert(query('.start [role="progressbar"]'), "Loading state should render progress bar during startup");
  await start.promise;
  tick = realTime();
  performance.now = () => tick;
  await render();
  assert.equal(query(".start"), null, "Loading state should clear once live");
  assert.equal(query("h1").textContent, "Gl 678 Dreskara I Terraced mesas");
  assert.equal(query(".sector"), null, "Sector coordinates should be removed from HUD");
  assert.match(query(".perf").title, /^hull 0\.12\.1 · .*@tune (32|64|128|256) × [124] · (WebGPU|Wasm) chart/);
  assert.equal(audio, undefined);
  query('button[aria-label="Mute audio"]').click();
  await render();
  query('button[aria-label="Unmute audio"]').click();
  await render();
  const sound = await audio.startRendering();
  assert(sound.getChannelData(0).some(v => Math.abs(v) > 0.0001), "Silent after first-gesture mute and unmute");
  assert.equal(query(".switcher"), null, "Header switcher clutter should be removed");
  assert.equal(query(".touch-stick"), null, "Touch joystick should stay hidden on desktop");
  // R key is removed: pressing KeyR must NOT reset away from the active world.
  window.dispatchEvent(new window.KeyboardEvent("keydown", { code: "KeyR" }));
  await render();
  assert.equal(query("h1").textContent, "Gl 678 Dreskara I Terraced mesas");
  const navigateTo = async (search) => {
    window.history.replaceState(null, "", "/universe/" + search);
    window.dispatchEvent(new window.Event("popstate"));
    await render();
  };
  await navigateTo(encodeAddress(0, 0, 0, 0));
  assert.equal(location.search, encodeAddress(0, 0, 0, 0));
  assert.equal(location.hash, "");
  assert.match(query("h1").textContent, /Meridian-1.*Oceanic fjord/);
  assert.match(query(".telemetry").textContent, /^-?[\d.]+ (m|km|Mm) · [\d.]+ (m|km|Mm)\/s$/);
  assert(query(".reticle"));
  assert.deepEqual(draws, [
    ["vs_shadow", 20], ["fs_reflect", 60], ["fs_ground", 0], ["fs_sea_depth", 40], ["fs_sea", 40],
  ]);
  const press = (code) => window.dispatchEvent(new window.KeyboardEvent("keydown", { code, cancelable: true }));
  const release = (code) => window.dispatchEvent(new window.KeyboardEvent("keyup", { code }));
  assert.equal(query(".system-pips"), null, "No sights on the canyon floor");
  assert.equal(press("Tab"), true, "Surface navigation must leave focus alone");
  assert.doesNotMatch(query(".telemetry").textContent, / · 0 m\/s$/);
  assert.equal(press("KeyS"), false);
  for (let i = 0; i < 6; i++) await render();
  release("KeyS");
  await render();
  assert.match(query(".telemetry").textContent, / · 0 m\/s$/);
  // Space rises vertically and Ctrl descends vertically from hover.
  assert.equal(press("Space"), false);
  for (let i = 0; i < 4; i++) await render();
  release("Space");
  assert.doesNotMatch(query(".telemetry").textContent, / · 0 m\/s$/);
  press("KeyS");
  for (let i = 0; i < 6; i++) await render();
  release("KeyS");
  await render();
  assert.match(query(".telemetry").textContent, / · 0 m\/s$/);
  // Shift alone boosts forward cleanly from hover.
  press("ShiftLeft");
  for (let i = 0; i < 6; i++) await render();
  release("ShiftLeft");
  assert.doesNotMatch(query(".telemetry").textContent, / · 0 m\/s$/);
  await navigateTo(encodeAddress(0, 0, 0, 0));
  // Observe the actual camera uploaded to Dawn without relying on slab offsets.
  let camera;
  GPUQueue.prototype.writeBuffer = function (buffer, offset, data, start, size) {
    if (buffer.label === "MapState") camera = new Float32Array(data, start, size / 4).slice();
    return writeBuffer.apply(this, arguments);
  };
  query('button[title$="(M)"]').click();
  await render();
  assert.equal(query('button[title$="(M)"]').getAttribute("aria-pressed"), "true");
  assert.equal(query(".map-panel h2").textContent, "Meridian");
  assert.equal(query(".map-lens"), null, "Map lens tabs should be removed (True Color default)");
  assert.equal(query(".map-jump"), null, "Map coordinate/locate/random form should be removed");
  assert.equal(query(".regime").textContent, "Galaxy");
  assert.deepEqual(draws, [], "Surface pass drew over the chart");
  assert.equal(query(".reticle"), null);
  assert.equal(query(".telemetry"), null);
  const canvas = query("canvas");
  canvas.setPointerCapture = (id) => assert.equal(id, 1);
  async function drag(dx, dy) {
    for (const type of ["pointerdown", "pointermove", "pointerup"]) {
      const down = type === "pointerdown";
      const ev = new window.MouseEvent(type, {
        button: 0, clientX: 40 + (down ? 0 : dx), clientY: 40 + (down ? 0 : dy), bubbles: true,
      });
      Object.defineProperty(ev, "pointerId", { value: 1 });
      canvas.dispatchEvent(ev);
    }
    await render();
  }
  const initial = camera;
  const angles = [0.55, 0.34].map(angle => initial.indexOf(Math.fround(angle)));
  assert(angles.every(i => i >= 0));
  await drag(height / 2, height / 2);
  for (const i of angles) assert(Math.abs(initial[i] - camera[i] - Math.PI) < 1e-5);
  await drag(height / 2, height / 2);
  for (const i of angles) assert(Math.abs(initial[i] - camera[i]) < 1e-5);
  const rotated = camera;
  press("Space");
  await drag(height, 0);
  release("Space");
  for (const i of angles) assert.equal(camera[i], rotated[i]);
  assert.notEqual(query(".map-panel h2").textContent, "Meridian");
  GPUQueue.prototype.writeBuffer = writeBuffer;
  console.log("Flight brake, full orbit through both poles and Space + Drag pan passed");
  const pannedName = query(".map-panel h2").textContent;
  assert.equal(query(".fold").getAttribute("aria-expanded"), "true");
  query(".fold").click();
  await render();
  assert(query(".map-panel.folded") && query(".map-body").hidden);
  assert.equal(query(".fold").getAttribute("aria-expanded"), "false");
  assert.equal(query(".fold").getAttribute("aria-controls"), query(".map-body").id);
  assert.equal(query(".map-panel h2").textContent, pannedName);
  query(".fold").click();
  await render();
  assert(!query(".map-body").hidden);
  assert.equal(query(".fold").getAttribute("aria-expanded"), "true");
  const mapButton = query('button[title$="(M)"]');
  const space = new window.KeyboardEvent("keydown", { code: "Space", bubbles: true, cancelable: true });
  mapButton.dispatchEvent(space);
  assert(space.defaultPrevented);
  mapButton.dispatchEvent(new window.KeyboardEvent("keyup", { code: "Space", bubbles: true }));
  await render();
  assert.equal(query(".map-panel h2").textContent, pannedName);
  const metas = Array.from(document.querySelectorAll(".planet-meta"), el => el.textContent);
  assert(metas.length >= 3 && metas.every(m => /^[\d.]+ AU$/.test(m)), "Map planet rows must show orbital AU distance: " + metas.join(", "));
  const planetName2 = query(".planet-pill:nth-child(2) .planet-name").textContent;
  // HUD ticks must keep the same buttons, or a click can land on a removed node.
  const planet = query(".planet-pill:nth-child(2)");
  for (let i = 0; i < 3; i++) await render();
  assert.equal(query(".planet-pill:nth-child(2)"), planet);
  const captureWarp = process.argv.includes("--capture-warp");
  if (captureWarp) {
    width = 1600;
    height = 900;
    observer();
    await render();
  }
  planet.click();
  await render();
  assert.equal(query(".map-panel"), null);
  assert.match(query(".system").textContent, /Warp/);
  // Constant-time FTL drive from Meridian-1 surface lasts 3.3s.
  for (let i = 0; i < 3.6 * 30; i++) {
    await render(1000 / 30);
    if (i === 50) {
      assert.equal(query(".system-pips"), null, "System pips must stay hidden during FTL");
    }
    if (captureWarp && i === 50) {
      assert.equal(query(".map-panel"), null);
      assert.match(query(".system").textContent, /Warp/);
      const buffer = device.createBuffer({
        size: width * height * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: width * 4 }, [width, height]);
        device.queue.submit([encoder.finish()]);
        await buffer.mapAsync(GPUMapMode.READ);
        assert(["bgra8unorm", "rgba8unorm"].includes(target.format));
        mkdirSync("qa/target4", { recursive: true });
        execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", target.format.slice(0, 4),
          "-s", width + "x" + height, "-i", "pipe:0", "-pix_fmt", "rgb24", "-frames:v", "1", "qa/target4/map-warp-punch.png"],
          { input: new Uint8Array(buffer.getMappedRange()) });
      } finally {
        buffer.destroy();
      }
    }
  }
  // Query string must NOT auto-mutate on flight/warp; Share modal creates exact-pose ?w= links on demand.
  assert.equal(location.search, encodeAddress(0, 0, 0, 0));
  assert(query("h1").textContent.startsWith(planetName2 + " "));
  assert.match(query(".system").textContent, /Orbit/);
  assert(query(".system-pips"), "Planetary orbit should have sights");
  assert.equal(query(".ecliptic"), null);
  press("KeyH");
  await render();
  assert.equal(query(".system-pips"), null);
  press("KeyH");
  await render();
  assert(query(".system-pips"));

  // Two well separated planets in view from the initial corona skim.
  history.replaceState(null, "", location.pathname + encodeAddress(8, 0, 0, 24));
  window.dispatchEvent(new window.Event("popstate"));
  await render();
  assert.equal(query(".ecliptic"), null);
  const visible = () => Array.from(document.querySelectorAll(".system-pip"), el => Number(el.dataset.slot));
  const locked = () => query('.system-pip[aria-pressed="true"]');
  assert.deepEqual(visible(), [0, 2, 4]);
  const pip = query('.system-pip[data-slot="0"]');
  // Unscanned system pips omit planet class spoilers until C scan completes.
  assert.match(pip.textContent, /^I · [\d.]+ Mm$/);
  press("KeyC");
  for (let i = 0; i < 14; i++) await render(120);
  assert.match(pip.textContent, /^I · \w+[\w ]* · [\d.]+ Mm$/);
  assert.equal(press("Tab"), false);
  await render();
  assert.equal(locked(), pip);
  assert.match(query(".pip-eta").textContent, /^ETA [\d.]+ s$/);
  assert.match(query(".regime").textContent, /^→ .* I$/);
  assert.equal(press("Tab"), false);
  await render();
  assert.equal(locked()?.dataset.slot, "2");
  assert.equal(query('.system-pip[data-slot="0"]'), pip);
  pip.click();
  await render();
  assert.equal(locked(), pip);
  const beforeThrust = pip.style.transform;
  press("KeyW");
  await render();
  release("KeyW");
  assert.notEqual(pip.style.transform, beforeThrust);
  assert.equal(locked(), pip);
  press("KeyH");
  await render();
  assert.equal(query(".system-pips"), null);
  assert.equal(press("Tab"), true);
  press("KeyH");
  await render();
  assert.equal(locked()?.dataset.slot, "0");
  press("KeyM");
  await render();
  assert.equal(query(".system-pips"), null);
  assert.equal(press("Tab"), true);
  press("KeyM");
  await render();
  assert(query(".system-pips"));
  console.log("Surface, orbit, star, click, Tab, thrust tracking, chart and photo sight gates passed");
  await navigateTo(encodeAddress(0, 0, 0, 0));
  assert.equal(document.querySelectorAll("nav button").length, 5, "Desktop dock should have Map, Camera, Share, Mute, Help");

  const photoMode = () => {
    assert.equal(query(".hud").children.length, 1);
    assert(query(".photo-shot"), "Photo mode must show screenshot camera button");
    assert.equal(query(".restore").textContent, "HShow HUD");
  };
  press("KeyH");
  await render();
  photoMode();
  assert(!query(".restore.shown"));
  window.dispatchEvent(new window.MouseEvent("mousemove", { buttons: 1 }));
  await render();
  assert(!query(".restore.shown"), "Steering must not reveal the hint");
  window.dispatchEvent(new window.MouseEvent("mousemove"));
  await render();
  assert(query(".restore.shown"));
  const beforePhotoShot = screenshots;
  query(".photo-shot").click();
  await render();
  assert.equal(screenshots, beforePhotoShot + 1, "Clicking camera icon in Photo Mode must capture clean screenshot");
  assert.match(downloads.at(-1), /^universe-.*\.png$/);
  press("KeyP");
  await render();
  assert.equal(screenshots, beforePhotoShot + 2, "Pressing P must capture clean screenshot");
  press("KeyM");
  await render();
  photoMode();
  assert(query(".photo.chart") && !query(".map-panel") && !query("nav"));
  press("KeyH");
  await render();
  assert(query(".map-panel") && query("nav"));
  press("KeyH");
  await render();
  photoMode();
  assert(query(".photo.chart") && !query(".map-panel") && !query("nav"));
  press("KeyM");
  await render();
  photoMode();
  query(".restore").click();
  await render();
  assert(query("nav") && !query(".photo"));
  press("KeyH");
  await render();
  photoMode();
  press("Escape");
  await render();
  assert(query("nav") && !query(".photo"));

  width = 394;
  height = 700;
  window.innerWidth = width;
  window.dispatchEvent(new window.Event("resize"));
  observer();
  press("KeyM");
  await render();
  assert(query(".map-panel.folded") && query(".map-body").hidden);
  query(".fold").click();
  await render();
  assert(!query(".map-body").hidden);
  press("KeyM");
  await render();
  query(".keymap").click();
  await render();
  assert.match(query(".help").textContent, /Boost/);
  const beforeDockShot = screenshots;
  query('nav button[aria-label="Take screenshot"]').click();
  await render();
  assert.equal(screenshots, beforeDockShot + 1, "Dock camera button must capture clean screenshot");
  query('button[aria-label="Share view"]').click();
  await render();
  assert(query(".share-backdrop"), "Share button must pause and open share modal");
  assert(query(".share-preview img")?.getAttribute("src"), "Share modal must display preview image of current view");
  assert.equal(document.querySelectorAll(".share-dl").length, 4, "Share modal must offer 4 download resolutions");
  query(".share-copy").click();
  await render();
  const sharedUrl = new URL(link);
  assert.equal(sharedUrl.origin + sharedUrl.pathname, "https://hull-lang.github.io/examples/universe/");
  const decodedShare = readPoseAddress(sharedUrl.search);
  assert(decodedShare && decodedShare.pose, "Share modal must copy an exact-pose link");
  assert.deepEqual(decodedShare.address, [0, 0, 0, 0]);
  press("Escape");
  await render();
  assert.equal(query(".share-backdrop"), null, "Escape must close share modal and resume flight");
  assert.equal(requests.length, 2);
  assert.equal(new Set(requests).size, 2, "Repeated startup fetch");
  const wasm = requests.filter(path => path.endsWith(".wasm"));
  assert.equal(wasm.length, 1);
  const exports = WebAssembly.Module.exports(new WebAssembly.Module(readFileSync(wasm[0])));
  assert(exports.some(e => e.name === "step"));
  assert.equal(requests.filter(path => path.endsWith(".wgsl")).length, 1);
  console.log("Production HUD, terrain, shadows, dive, chart, warp, photo mode, resize, link and single fetch per file passed");

  // Two complete telemetry windows on a 240 Hz display. The 120 Hz fixed
  // step should submit one frame for every two display callbacks.
  const before = submitted;
  for (let i = 0; i < 540; i++) {
    tick += 1000 / 240;
    callback(tick);
    if (i % 16 === 0) await device.queue.onSubmittedWorkDone();
  }
  await device.queue.onSubmittedWorkDone();
  await next();
  assert.deepEqual(errors, []);
  const fps = Number(query(".perf").textContent.match(/(\d+) FPS/)[1]);
  assert(Math.abs(fps - 120) <= 1, "Frame counter reported " + fps + " FPS");
  assert(Math.abs(submitted - before - 270) <= 1, "Expected one render for two callbacks");
  console.log("Simulated 240 Hz display, measured", fps, "FPS submitted");

  performance.now = realTime;
  device.destroy();
  await device.lost;
  await next();
  assert.deepEqual(errors.map((e) => e.reason), ["destroyed"]);
  assert(query(".fallback"));
  assert(!query(".hud") && !callback && !observer);
  errors.length = 0;
  start = Promise.withResolvers();
  // iPadOS can request the desktop site. Exercise the touch fallback
  // in the production entry without the mobile client hint.
  Object.defineProperties(navigator, {
    userAgent: { value: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15) AppleWebKit/605.1.15 Safari/605.1.15", configurable: true },
    maxTouchPoints: { value: 5, configurable: true },
  });
  window.devicePixelRatio = 3;
  dpr = 1.5;
  query(".fallback button").click();
  await start.promise;
  tick = realTime();
  performance.now = () => tick;
  await render();
  assert.match(query("h1").textContent, /Meridian-1/);
  // Touch profile reveals camera joystick, Cruise toggle, Scan, Map, Photo, Share, Photo Mode and Mute.
  const stick = query(".touch-stick");
  const cruiseBtn = query(".touch-cruise");
  const touchScanBtn = query(".touch-scan");
  const touchMapBtn = query(".touch-map");
  const touchShotBtn = query('.touch-actions button[aria-label="Take screenshot"]');
  const touchShareBtn = query('.touch-actions button[aria-label="Share view"]');
  const touchPhotoBtn = query('.touch-actions button[aria-label="Photo mode"]');
  assert(stick && cruiseBtn && touchScanBtn && touchMapBtn && touchShotBtn && touchShareBtn && touchPhotoBtn,
    "Touch flight HUD must expose full controls (joystick, Cruise, Scan, Map, Photo, Share, Photo mode)");
  assert.equal(query("nav"), null, "Desktop dock should stay hidden during touch flight");
  const beforeTouchShot = screenshots;
  touchShotBtn.click();
  await render();
  assert.equal(screenshots, beforeTouchShot + 1, "Touch camera button must capture clean screenshot");
  touchScanBtn.click();
  await render();
  // Toggle Cruise on touch and verify speed rises from hover without holding.
  press("KeyS");
  for (let i = 0; i < 6; i++) await render();
  release("KeyS");
  await render();
  assert.match(query(".telemetry").textContent, / · 0 m\/s$/);
  const pEv = (type, id, x = 0, y = 0) => {
    const ev = new window.MouseEvent(type, { button: 0, clientX: x, clientY: y, bubbles: true });
    Object.defineProperty(ev, "pointerId", { value: id });
    Object.defineProperty(ev, "pointerType", { value: "touch" });
    return ev;
  };
  cruiseBtn.click();
  await render();
  assert.equal(cruiseBtn.getAttribute("aria-pressed"), "true");
  for (let i = 0; i < 6; i++) await render();
  assert.doesNotMatch(query(".telemetry").textContent, / · 0 m\/s$/, "Touch Cruise toggle must accelerate ship");
  cruiseBtn.click();
  await render();
  assert.equal(cruiseBtn.getAttribute("aria-pressed"), "false");
  // Camera joystick pointer capture, active state and release without driving forward thrust.
  stick.setPointerCapture = () => {};
  stick.getBoundingClientRect = () => ({ left: 20, top: 500, width: 116, height: 116, right: 136, bottom: 616 });
  stick.dispatchEvent(pEv("pointerdown", 11, 110, 520));
  await render();
  assert.equal(stick.getAttribute("data-active"), "true");
  stick.dispatchEvent(pEv("pointerup", 11, 110, 520));
  await render();
  assert.equal(stick.getAttribute("data-active"), "false");
  // Touch Map button opens the Galaxy Map and hides flight stick/Cruise.
  touchMapBtn.click();
  await render();
  assert(query(".map-panel") && !query(".touch-stick") && !query(".touch-cruise"));
  assert.deepEqual(requests.slice(2).sort(), requests.slice(0, 2).sort(), "Unexpected requests after recovery");
  console.log("Device loss stopped the loop. The iPadOS profile rendered at 1.5× on a 3× display and passed touch joystick/Cruise/Map checks.");
} finally {
  GPUQueue.prototype.writeBuffer = writeBuffer;
  delete navigator.userAgent;
  delete navigator.maxTouchPoints;
  passes.setPipeline = setPipeline;
  passes.drawIndexedIndirect = drawIndexedIndirect;
  performance.now = realTime;
  target?.destroy();
  device?.destroy();
  await next();
  console.error = log;
  delete navigator.gpu;
  window.close();
}
