import { createGpuContext } from "@hull-lang/sdk";
import { createHullStage } from "@hull-lang/sdk/solid";
import { createSignal, For, onCleanup, Show } from "solid-js";
import { createUniverseAudio } from "./audio";
import { HULL_VERSION } from "./compute";
import { createUniverse } from "./engine";
import { detectIsMobile } from "./graphics";
import {
  applyResolvedAddress,
  connectControls,
  encodePoseAddress,
  inspectChartNode,
  instruments,
  projectSystemPips,
  resolveInitialAddress,
  sectorSignature,
  type SectorPreview,
} from "./navigation";
import { createProgramStreaming, type HullProgram } from "./sim/main.hull?wasm";

const flightShortcuts = [
  ["Steer 360°", "Drag / Click"],
  ["Forward / strafe", "W A D"],
  ["Brake to stop", "S"],
  ["Move up / down", "Space / Ctrl"],
  ["Boost", "Shift"],
  ["Lock target", "Click / Tab"],
  ["Scan system", "C"],
  ["Galaxy Map", "M"],
  ["Take photo", "P"],
  ["Photo mode", "H"],
];

const mapShortcuts = [
  ["Orbit 360°", "Drag"],
  ["Pan", "Space + Drag"],
  ["Zoom", "Scroll / Pinch"],
  ["Move", "W A S D"],
  ["Inspect / warp", "Click / Double-click"],
  ["Take photo", "P"],
  ["Close map", "M / Esc"],
];

const DEPLOYED_URL = "https://hull-lang.github.io/examples/universe/";

const isNarrow = () => window.innerWidth <= 640;
const detectTouch = () =>
  Boolean(window.matchMedia?.("(pointer: coarse)")?.matches) || (navigator.maxTouchPoints ?? 0) > 0;
const STICK_RADIUS = 28;

const ICON_CAMERA = "M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2zM12 17a4 4 0 1 0 0-8 4 4 0 0 0 0 8z";
const ICON_SHARE = "M4 12v8a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8M16 6l-4-4-4 4M12 2v13";
const ICON_EYE_OFF = "M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19M1 1l22 22";
const ICON_MAP = "M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20ZM2 12h20M12 2a15 15 0 0 1 0 20M12 2a15 15 0 0 0 0 20";
const ICON_SCAN = "M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20Zm0 4a6 6 0 1 0 0 12 6 6 0 0 0 0-12Zm0 4a2 2 0 1 0 0 4 2 2 0 0 0 0-4Z";
const ICON_MUTE = "M11 5 6 9H2v6h4l5 4V5Zm11 4-6 6m0-6 6 6";
const ICON_SOUND = "M11 5 6 9H2v6h4l5 4V5Zm4.5 3.5a5 5 0 0 1 0 7m3-10a9 9 0 0 1 0 13";

function Icon(props: { path: string }) {
  return (
    <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor"
      stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d={props.path} />
    </svg>
  );
}

export function App() {
  let canvasEl: HTMLCanvasElement | undefined;
  let controls: ReturnType<typeof connectControls> | undefined;
  let activeProg: HullProgram | undefined;
  let lastSectorSig = "";
  const audio = createUniverseAudio();
  const [hud, setHud] = createSignal<ReturnType<typeof instruments>>();
  // Stable signal updated ONLY when selected star/sector changes — prevents Solid <For>
  // from recreating planet buttons during 100 ms HUD ticks so clicks NEVER drop!
  const [selectedSector, setSelectedSector] = createSignal<SectorPreview | undefined>();
  const [telemetry, setTelemetry] = createSignal("");
  const [tune, setTune] = createSignal("");
  const [help, setHelp] = createSignal(false);
  const [muted, setMuted] = createSignal(false);
  const [notice, setNotice] = createSignal("");
  const [photo, showPhoto] = createSignal(false);
  const [projection, setProjection] = createSignal<ReturnType<typeof projectSystemPips>>();
  const [restoreHint, setRestoreHint] = createSignal(false);
  const [isTouch, setIsTouch] = createSignal(detectTouch());
  const [knob, setKnob] = createSignal({ x: 0, y: 0, active: false });
  const [cruising, setCruising] = createSignal(false);
  const [loadProgress, setLoadProgress] = createSignal(0.05);
  const [loadPhase, setLoadPhase] = createSignal("Initializing WebGPU");
  interface ShareState {
    url: string;
    name: string;
    previewUrl: string;
    blob: Blob;
    width: number;
    height: number;
    copied: boolean;
  }
  const [shareModal, setShareModal] = createSignal<ShareState | undefined>();
  let stickPointerId: number | undefined;
  let narrow = isNarrow();
  const [folded, setFolded] = createSignal(narrow);
  let timer: number | undefined;
  let hintTimer: number | undefined;

  function clearTouch() {
    stickPointerId = undefined;
    setKnob({ x: 0, y: 0, active: false });
    setCruising(false);
    controls?.setTouchStick(0, 0);
    controls?.setTouchCruise(false);
  }

  function updateStick(el: HTMLDivElement, clientX: number, clientY: number) {
    const rect = el.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.5;
    const dx = clientX - cx;
    const dy = clientY - cy;
    const dist = Math.hypot(dx, dy);
    const clamped = Math.min(STICK_RADIUS, dist);
    const scale = dist > 0 ? clamped / dist : 0;
    const kx = dx * scale;
    const ky = dy * scale;
    setKnob({ x: kx, y: ky, active: true });
    controls?.setTouchStick(kx / STICK_RADIUS, -ky / STICK_RADIUS);
  }

  function onStickDown(ev: PointerEvent & { currentTarget: HTMLDivElement }) {
    ev.stopPropagation();
    if (stickPointerId !== undefined) return;
    stickPointerId = ev.pointerId;
    ev.currentTarget.setPointerCapture?.(ev.pointerId);
    updateStick(ev.currentTarget, ev.clientX, ev.clientY);
  }

  function onStickMove(ev: PointerEvent & { currentTarget: HTMLDivElement }) {
    if (ev.pointerId !== stickPointerId) return;
    ev.stopPropagation();
    updateStick(ev.currentTarget, ev.clientX, ev.clientY);
  }

  function onStickEnd(ev: PointerEvent) {
    if (ev.pointerId !== stickPointerId) return;
    ev.stopPropagation();
    stickPointerId = undefined;
    setKnob({ x: 0, y: 0, active: false });
    controls?.setTouchStick(0, 0);
  }

  function toggleCruise(ev: MouseEvent) {
    ev.stopPropagation();
    const next = !cruising();
    setCruising(next);
    controls?.setTouchCruise(next);
  }

  function notify(message: string) {
    window.clearTimeout(timer);
    setNotice(message);
    timer = window.setTimeout(() => setNotice(""), 3200);
  }

  let canvasW = 0;
  let canvasH = 0;
  let hadPips = false;
  let captureMode: "none" | "download" | "share" = "none";

  function triggerDownload(blob: Blob, suffix: string) {
    const label = (shareModal()?.name ?? hud()?.name ?? "universe")
      .toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `universe-${label || "view"}${suffix}.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function saveCanvasBlob(blob: Blob | null) {
    if (!blob) {
      notify("Could not capture screenshot");
      return;
    }
    triggerDownload(blob, "");
    if (!photo()) notify("Screenshot saved");
  }

  function closeShare() {
    const prev = shareModal();
    if (prev) URL.revokeObjectURL(prev.previewUrl);
    setShareModal(undefined);
  }

  function openShareWithBlob(blob: Blob | null) {
    if (!blob || !activeProg || !canvasEl) {
      notify("Could not capture view");
      return;
    }
    const prev = shareModal();
    if (prev) URL.revokeObjectURL(prev.previewUrl);
    const previewUrl = URL.createObjectURL(blob);
    const isLocal = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
    const baseUrl = isLocal ? DEPLOYED_URL : location.origin + location.pathname.replace(/index\.html$/, "");
    const url = baseUrl + encodePoseAddress(activeProg);
    setHelp(false);
    clearTouch();
    if (document.pointerLockElement === canvasEl) document.exitPointerLock();
    setShareModal({
      url,
      name: hud()?.name ?? "Universe",
      previewUrl,
      blob,
      width: canvasEl.width || canvasEl.clientWidth || 1920,
      height: canvasEl.height || canvasEl.clientHeight || 1080,
      copied: false,
    });
  }

  async function downloadResolution(targetW: number, targetH: number, label: string) {
    const s = shareModal();
    if (!s) return;
    if (targetW === s.width && targetH === s.height) {
      triggerDownload(s.blob, `-${targetW}x${targetH}`);
      notify(`Saved ${label}`);
      return;
    }
    try {
      const img = new Image();
      img.src = s.previewUrl;
      await img.decode();
      const out = document.createElement("canvas");
      out.width = targetW;
      out.height = targetH;
      const g = out.getContext("2d");
      if (!g) {
        triggerDownload(s.blob, "");
        return;
      }
      g.imageSmoothingEnabled = true;
      g.imageSmoothingQuality = "high";
      const srcAspect = img.naturalWidth / Math.max(1, img.naturalHeight);
      const dstAspect = targetW / targetH;
      let sx = 0, sy = 0, sw = img.naturalWidth, sh = img.naturalHeight;
      if (srcAspect > dstAspect) {
        sw = Math.round(img.naturalHeight * dstAspect);
        sx = Math.round((img.naturalWidth - sw) * 0.5);
      } else {
        sh = Math.round(img.naturalWidth / dstAspect);
        sy = Math.round((img.naturalHeight - sh) * 0.5);
      }
      g.drawImage(img, sx, sy, sw, sh, 0, 0, targetW, targetH);
      out.toBlob((resized) => {
        if (resized) {
          triggerDownload(resized, `-${targetW}x${targetH}`);
          notify(`Saved ${label}`);
        } else {
          triggerDownload(s.blob, "");
        }
      }, "image/png");
    } catch {
      triggerDownload(s.blob, "");
    }
  }

  async function copyShareUrl() {
    const s = shareModal();
    if (!s) return;
    try {
      await navigator.clipboard.writeText(s.url);
      setShareModal({ ...s, copied: true });
      notify("Exact location & view copied");
    } catch {
      notify("Clipboard unavailable");
    }
  }

  async function nativeShareUrl() {
    const s = shareModal();
    if (!s || typeof navigator.share !== "function") return;
    try {
      await navigator.share({ title: `Universe · ${s.name}`, url: s.url });
    } catch {
      // Ignore user cancel.
    }
  }

  function requestScreenshot() {
    if (!activeProg || !canvasEl) return;
    if (shareModal()) {
      const s = shareModal();
      if (s) triggerDownload(s.blob, "");
      return;
    }
    captureMode = "download";
  }

  function openShareModal() {
    if (!activeProg || !canvasEl) return;
    if (shareModal()) {
      closeShare();
      return;
    }
    captureMode = "share";
  }

  function syncPips() {
    if (!activeProg || !canvasEl) return;
    const w = canvasW || canvasEl.clientWidth;
    const h = canvasH || canvasEl.clientHeight;
    const next = projectSystemPips(activeProg, w, h);
    if (!next && !hadPips) return;
    hadPips = Boolean(next);
    setProjection(next);
  }

  function setPhoto(active: boolean) {
    // Hide both the GPU sights and the HTML instruments in the same frame.
    if (activeProg) activeProg.tables.Flight.photo[0] = Number(active);
    showPhoto(active);
    syncPips();
  }

  function onPhotoKey(ev: KeyboardEvent) {
    if (ev.ctrlKey || ev.altKey || ev.metaKey || ev.repeat) return;
    if (shareModal()) {
      if (ev.code === "Escape") {
        ev.preventDefault();
        closeShare();
      }
      return;
    }
    if (ev.target instanceof HTMLInputElement || !activeProg) return;
    if (ev.code === "KeyP") {
      ev.preventDefault();
      requestScreenshot();
      return;
    }
    if (ev.code !== "KeyH") return;
    setHelp(false);
    setRestoreHint(false);
    setPhoto(!photo());
  }

  // Steering also moves the mouse. Only a free pointer reveals the hint.
  function onPhotoMouse(ev: MouseEvent) {
    if (!photo() || ev.buttons !== 0 || document.pointerLockElement) return;
    window.clearTimeout(hintTimer);
    setRestoreHint(true);
    hintTimer = window.setTimeout(() => setRestoreHint(false), 1800);
  }

  // Keep the pilot's choice until the viewport crosses the breakpoint.
  function onResize() {
    setIsTouch(detectTouch());
    if (narrow === isNarrow()) return;
    narrow = !narrow;
    setFolded(narrow);
  }

  function onTouchDetect(ev: PointerEvent) {
    if (ev.pointerType === "touch" && !isTouch()) setIsTouch(true);
  }

  window.addEventListener("resize", onResize);
  window.addEventListener("blur", clearTouch);
  window.addEventListener("pointerdown", onTouchDetect, { passive: true });
  window.addEventListener("keydown", onPhotoKey);
  window.addEventListener("mousemove", onPhotoMouse);
  onCleanup(() => {
    window.removeEventListener("resize", onResize);
    window.removeEventListener("blur", clearTouch);
    window.removeEventListener("pointerdown", onTouchDetect);
    window.removeEventListener("keydown", onPhotoKey);
    window.removeEventListener("mousemove", onPhotoMouse);
    window.clearTimeout(timer);
    window.clearTimeout(hintTimer);
    closeShare();
    audio.dispose();
  });

  function syncSelectedSector(prog: HullProgram) {
    const sig = sectorSignature(prog);
    if (sig === lastSectorSig) return;
    lastSectorSig = sig;
    if (sig === "closed") {
      setSelectedSector(undefined);
    } else {
      setSelectedSector(inspectChartNode(prog, prog.tables.MapState.selected_idx[0] ?? 0));
    }
  }

  function refreshHud() {
    if (!activeProg) return;
    syncPips();
    syncSelectedSector(activeProg);
    setHud(instruments(activeProg));
  }

  function toggleMute() {
    controls?.wakeAudio();
    const next = !muted();
    setMuted(next);
    audio.setMuted(next);
  }

  const stage = createHullStage(
    () => canvasEl,
    async (canvas, { signal, fallback }) => {
      setIsTouch(detectTouch());
      setLoadProgress(0.06);
      setLoadPhase("Initializing WebGPU");
      const [gpu, wasm] = await Promise.allSettled([
        createGpuContext(canvas, {
          signal, srgb: false, maxDpr: detectIsMobile() ? 1.5 : 2, powerPreference: "high-performance", onLost: fallback, onError: fallback,
        }),
        createProgramStreaming(),
      ]);
      if (gpu.status === "rejected") {
        if (wasm.status === "fulfilled") wasm.value.dispose();
        throw gpu.reason;
      }
      if (wasm.status === "rejected") {
        gpu.value.dispose();
        throw wasm.reason;
      }
      const ctx = gpu.value;
      const prog = wasm.value;
      activeProg = prog;
      try {
        signal.throwIfAborted();
        setLoadProgress(0.12);
        setLoadPhase("Seeding universe");
        prog.actions.reset();
        const initial = resolveInitialAddress(prog, location.search);
        applyResolvedAddress(prog, initial.address, initial.pose);
        prog.tables.Flight.photo[0] = Number(photo());
        const flight = await createUniverse(ctx, prog, signal, (progress, phase) => {
          setLoadProgress(progress);
          setLoadPhase(phase);
        });
        signal.throwIfAborted();
        controls = connectControls(
          prog,
          canvas,
          signal,
          notify,
          (value) => {
            setPhoto(false);
            setHelp(value ?? !help());
          },
          refreshHud,
          audio.unlock,
          () => Boolean(shareModal()),
        );
        const { workgroup, items } = flight.tune;
        const backend = flight.route.backend === "wasm" ? "Wasm" : "WebGPU";
        setTune(`@tune ${workgroup} × ${items} · ${backend} chart · FFT Ocean`);

        let nextUpdate = 0;
        let nextAudio = 0;
        let measuredSince = performance.now();
        let presented = 0;
        let fps = "— FPS";
        const audioState = {
          speed: 0, height: 0, warp: 0, supercruise: 0, cruisePulse: 0,
          scanPulse: 0, submerged: 0, splash: 0, mapOpen: false,
        };
        const STEP = 1 / 120;
        let rafId = 0;
        let prevTs = 0;
        let acc = 0;
        let loopRunning = false;
        const onVisibility = () => {
          if (document.hidden) {
            prevTs = 0;
            acc = 0;
          }
        };
        document.addEventListener("visibilitychange", onVisibility);
        const tickLoop = (ts: number) => {
          if (!loopRunning || signal.aborted || ctx.disposed) return;
          rafId = requestAnimationFrame(tickLoop);
          if (document.hidden) {
            prevTs = 0;
            acc = 0;
            return;
          }
          let rawDt = prevTs > 0 ? Math.min(Math.max(0, (ts - prevTs) * 0.001), 0.1) : STEP;
          prevTs = ts;
          // Snap vsync jitter (e.g. 120 Hz ProMotion 8.2–8.5 ms or 60 Hz 16.5–16.8 ms)
          // to exact 120 Hz substeps so panning never drops (0-step) or doubles (2-step),
          // while 240 Hz displays (4.17 ms) still accumulate to exact 120 FPS submitted.
          const snapped = Math.round(rawDt * 120);
          if (snapped >= 1 && snapped <= 4 && Math.abs(rawDt - snapped * STEP) < 0.0012) {
            rawDt = snapped * STEP;
          }
          acc += rawDt;
          let stepsRan = 0;
          while (acc >= STEP && stepsRan < 4) {
            if (!shareModal()) {
              controls?.tick(STEP);
              prog.actions.step(STEP);
            }
            acc -= STEP;
            stepsRan++;
          }
          if (stepsRan === 4 && acc > STEP) acc = STEP;
          if (stepsRan === 0) return;
          if (shareModal()) {
            audio.update({ ...audioState, mapOpen: true });
            return;
          }
          try {
            const mode = captureMode;
            if (mode !== "none") {
              captureMode = "none";
              const prevPhoto = prog.tables.Flight.photo[0] ?? 0;
              prog.tables.Flight.photo[0] = 1;
              flight.frame(ctx.getCurrentView(), stepsRan * STEP);
              canvas.toBlob(mode === "share" ? openShareWithBlob : saveCanvasBlob, "image/png");
              prog.tables.Flight.photo[0] = prevPhoto;
            } else {
              flight.frame(ctx.getCurrentView(), stepsRan * STEP);
            }
            // Keep in-system planet diamonds & labels locked to every rendered frame (120 Hz).
            syncPips();
            const now = performance.now();
            if (now >= nextAudio) {
              nextAudio = now + 33;
              const F = prog.tables.Flight;
              audioState.speed = F.speed[0] ?? 0;
              audioState.height = F.height[0] ?? 0;
              audioState.warp = F.warp[0] ?? 0;
              audioState.supercruise = F.supercruise[0] ?? 0;
              audioState.cruisePulse = F.cruise_pulse[0] ?? 0;
              audioState.scanPulse = F.scan_pulse[0] ?? 0;
              audioState.submerged = F.submerged[0] ?? 0;
              audioState.splash = F.splash[0] ?? 0;
              audioState.mapOpen = (prog.tables.MapState.open[0] ?? 0) === 1;
              audio.update(audioState);
            }
            presented++;
            if (now - measuredSince >= 1000) {
              fps = Math.round(1000 * presented / (now - measuredSince)) + " FPS";
              measuredSince = now;
              presented = 0;
            }
            if (now < nextUpdate) return;
            nextUpdate = now + 100;
            syncSelectedSector(prog);
            const data = instruments(prog);
            setHud(data);
            const gpuMs = (flight.timer.getPassUs().totalUs ?? 0) / 1000;
            setTelemetry(fps + (flight.timer.supported ? " · " + gpuMs.toFixed(1) + " ms" : ""));
          } catch (error) {
            fallback(error);
          }
        };
        const loop = {
          start: () => {
            if (loopRunning) return;
            loopRunning = true;
            rafId = requestAnimationFrame(tickLoop);
          },
          dispose: () => {
            loopRunning = false;
            cancelAnimationFrame(rafId);
            document.removeEventListener("visibilitychange", onVisibility);
          },
        };
        canvasW = canvas.clientWidth;
        canvasH = canvas.clientHeight;
        const observer = new ResizeObserver(() => {
          if (signal.aborted || ctx.disposed) return;
          canvasW = canvas.clientWidth;
          canvasH = canvas.clientHeight;
          try {
            flight.resize();
          } catch (error) {
            fallback(error);
          }
        });
        observer.observe(canvas);
        loop.start();
        return () => {
          controls = undefined;
          activeProg = undefined;
          lastSectorSig = "";
          observer.disconnect();
          loop.dispose();
          flight.dispose();
          prog.dispose();
          ctx.dispose();
        };
      } catch (error) {
        activeProg = undefined;
        prog.dispose();
        ctx.dispose();
        throw error;
      }
    },
    { onError: (error) => console.error("Universe", error) },
  );

  return (
    <main onContextMenu={(ev) => ev.preventDefault()}>
      <canvas ref={canvasEl} tabindex="0" aria-label="Universe flight. Drag to steer 360 degrees, W A D to fly and strafe, S to brake, Space and Ctrl to move vertically, Shift to boost, M for Galaxy Map, P to take a photo, or H for photo mode." />
      <Show when={stage.status() === "loading"}>
        <div role="status" class="start" aria-live="polite">
          <div class="start-veil" aria-hidden="true" />
          <div class="start-card">
            <svg class="start-orbit" viewBox="0 0 64 64" width="52" height="52" fill="none" aria-hidden="true">
              <circle cx="32" cy="32" r="24" stroke="rgba(243,252,255,0.12)" stroke-width="1" />
              <path d="M32 8a24 24 0 0 1 20.8 12" stroke="var(--mint)" stroke-width="1.5" stroke-linecap="round" />
              <circle cx="32" cy="32" r="3.5" fill="var(--mint)" />
            </svg>
            <div class="start-title">Universe</div>
            <div class="load-track" role="progressbar" aria-valuemin={0} aria-valuemax={100}
              aria-valuenow={Math.round(loadProgress() * 100)} aria-label={loadPhase()}>
              <div class="load-fill" style={{ transform: `scaleX(${loadProgress()})` }} />
            </div>
            <div class="start-phase">{loadPhase()} · {Math.round(loadProgress() * 100)}%</div>
          </div>
        </div>
      </Show>
      <Show when={stage.status() === "fallback"}>
        <aside class="fallback" role="alert">
          <h1>Universe</h1>
          <p>WebGPU could not start. Check that hardware acceleration is enabled.</p>
          <button type="button" onClick={stage.retry}>Retry</button>
        </aside>
      </Show>
      <Show when={stage.status() === "live" && hud()}>
        {(read) => (
          <div class="hud">
            <Show
              when={!photo()}
              fallback={
                <div class={read().mapOpen ? "photo chart" : "photo"}>
                  <div class={restoreHint() || isTouch() ? "photo-bar shown" : "photo-bar"}>
                    <button type="button" class="photo-shot" aria-label="Take screenshot" title="Take photo (P)"
                      onPointerDown={(ev) => ev.stopPropagation()} onClick={requestScreenshot}>
                      <Icon path={ICON_CAMERA} />
                    </button>
                    <button type="button" class={restoreHint() ? "restore shown" : "restore"} aria-label="Exit photo mode"
                      onPointerDown={(ev) => ev.stopPropagation()} onClick={() => setPhoto(false)}>
                      <kbd>H</kbd>Show HUD
                    </button>
                  </div>
                </div>
              }
            >
              <Show when={projection()}>
                {(view) => (
                  <div class="system-pips" role="group" aria-label="In-system sights">
                    <For each={view().pips}>
                      {(pip) => {
                        // Positions change every frame. Keep the same button
                        // when telemetry refreshes or the sight is pinned.
                        const current = () => { view(); return pip; };
                        return (
                          <Show when={current().onScreen || current().locked}>
                            <button type="button" class={current().onScreen ? "system-pip" : "system-pip edge"}
                              aria-label={"Lock " + current().label} aria-pressed={current().locked ? "true" : "false"}
                              data-slot={pip.slot} onClick={() => controls?.lockBody(pip.slot)}
                              style={{
                                transform: `translate3d(${current().screenX}px,${current().screenY}px,0)`,
                                "--bearing": current().rotation + "rad",
                                "--visibility": String(0.25 + 0.56 * Math.cos(current().offAxisAngle) ** 4),
                              }}>
                              <Show when={current().onScreen}>
                                <Show when={current().labelY}>
                                  <span class="pip-label" style={{
                                    transform: `translate3d(${current().labelX - current().screenX}px,${current().labelY - current().screenY}px,0)`,
                                  }}>{current().label}</span>
                                </Show>
                                <Show when={current().locked}><span class="pip-eta">{current().eta}</span></Show>
                              </Show>
                            </button>
                          </Show>
                        );
                      }}
                    </For>
                  </div>
                )}
              </Show>
              <header>
                <div class="world">
                  <h1><span>{read().name}</span> {read().biome.split(" · ")[0]}</h1>
                </div>
                <div class="system">
                  <div class="regime">{read().mapOpen ? "Galaxy" : read().regime}</div>
                </div>
              </header>

              <Show when={!read().mapOpen && !read().tour}>
                <div class="reticle" aria-hidden="true">
                  <svg width="72" height="36" viewBox="-36 -18 72 36" fill="none" stroke="currentColor" stroke-width="1">
                    <g style={{ transform: "rotate(" + read().roll + "rad)" }}>
                      <path d="M-33 0h15l4 4M33 0H18l-4 4" />
                    </g>
                    <circle r="2" />
                  </svg>
                </div>
              </Show>

              <Show when={!read().mapOpen}>
                <div class="telemetry" role="group" aria-label={read().altLabel + " and speed"} title={read().altLabel + " · Speed"}>
                  {read().altitude} · {read().speed}
                </div>
              </Show>
              <div class="perf" title={"hull " + HULL_VERSION + " · Submitted frames per second and GPU pass time · " + tune()}>{telemetry()}</div>

              <Show when={selectedSector()}>
                {(sel) => (
                  <aside class={folded() ? "map-panel folded" : "map-panel"} aria-label="Galaxy Map Inspector">
                    <div class="map-head">
                      <h2>{sel().starName}</h2>
                      <button type="button" class="close fold" aria-label="System details" aria-controls="system-details"
                        aria-expanded={folded() ? "false" : "true"} title={folded() ? "Expand" : "Collapse"}
                        onClick={() => setFolded(!folded())}>
                        <Icon path="m6 15 6-6 6 6" />
                      </button>
                      <button type="button" class="close" aria-label="Close Galaxy Map" onClick={() => controls?.command("map")}>
                        <Icon path="m6 6 12 12M18 6 6 18" />
                      </button>
                      <div class="map-sub">
                        {sel().spectral}
                        {sel().starCount === 2 ? " · Binary" : ""}
                        {sel().isCurrent ? " · Current" : ""}
                        {read().mapRegion ? " · " + read().mapRegion : ""}
                      </div>
                    </div>

                    <div class="map-body" id="system-details" hidden={folded()}>
                      <div class="map-planets">
                        <For each={sel().planets}>
                          {(pl) => (
                            <button
                              type="button"
                              class="planet-pill"
                              onClick={() => controls?.warpTo(sel().sx, sel().sy, sel().sz, pl.slot)}
                              title={`Warp to ${pl.name}`}
                            >
                              <span class="planet-name">{pl.name}</span>
                              <span class="planet-meta">{pl.orbitLabel}</span>
                            </button>
                          )}
                        </For>
                      </div>
                    </div>
                  </aside>
                )}
              </Show>

              <Show when={isTouch() && !read().mapOpen}>
                <div
                  class="touch-stick"
                  role="application"
                  aria-label="Camera joystick"
                  data-active={knob().active ? "true" : "false"}
                  onPointerDown={onStickDown}
                  onPointerMove={onStickMove}
                  onPointerUp={onStickEnd}
                  onPointerCancel={onStickEnd}
                  onLostPointerCapture={onStickEnd}
                >
                  <div
                    class="touch-knob"
                    style={{ transform: `translate(${knob().x}px,${knob().y}px)` }}
                  />
                </div>
                <div class="touch-actions" role="group" aria-label="Touch flight controls">
                  <div class="touch-tools">
                    <button
                      type="button"
                      class="touch-icon"
                      aria-label="Take screenshot"
                      onPointerDown={(ev) => ev.stopPropagation()}
                      onClick={requestScreenshot}
                    >
                      <Icon path={ICON_CAMERA} />
                    </button>
                    <button
                      type="button"
                      class="touch-icon"
                      aria-label="Share view"
                      onPointerDown={(ev) => ev.stopPropagation()}
                      onClick={openShareModal}
                    >
                      <Icon path={ICON_SHARE} />
                    </button>
                    <button
                      type="button"
                      class="touch-icon"
                      aria-label="Photo mode"
                      onPointerDown={(ev) => ev.stopPropagation()}
                      onClick={() => { clearTouch(); setPhoto(true); }}
                    >
                      <Icon path={ICON_EYE_OFF} />
                    </button>
                    <button
                      type="button"
                      class="touch-icon"
                      aria-label={muted() ? "Unmute audio" : "Mute audio"}
                      onPointerDown={(ev) => ev.stopPropagation()}
                      onClick={toggleMute}
                    >
                      <Icon path={muted() ? ICON_MUTE : ICON_SOUND} />
                    </button>
                  </div>
                  <div class="touch-row">
                    <button
                      type="button"
                      class="touch-scan"
                      aria-label="Scan system"
                      onPointerDown={(ev) => ev.stopPropagation()}
                      onClick={() => controls?.command("scan")}
                    >
                      <Icon path={ICON_SCAN} />
                      Scan
                    </button>
                    <button
                      type="button"
                      class="touch-map"
                      aria-label="Galaxy Map"
                      onPointerDown={(ev) => ev.stopPropagation()}
                      onClick={() => { clearTouch(); controls?.command("map"); }}
                    >
                      <Icon path={ICON_MAP} />
                      Map
                    </button>
                  </div>
                  <button
                    type="button"
                    class="touch-cruise"
                    aria-label="Toggle cruise"
                    aria-pressed={cruising() ? "true" : "false"}
                    onPointerDown={(ev) => ev.stopPropagation()}
                    onClick={toggleCruise}
                  >
                    <Icon path="m17 14-5-5-5 5m10 5-5-5-5 5" />
                    Cruise
                  </button>
                </div>
              </Show>

              <Show when={!isTouch() || read().mapOpen}>
                <nav class={read().mapOpen || help() ? "awake" : ""} aria-label="Flight controls">
                  <button type="button" aria-pressed={read().mapOpen ? "true" : "false"} title="Galaxy Map (M)" onClick={() => { clearTouch(); controls?.command("map"); }}>
                    <Icon path={ICON_MAP} />
                    Map<kbd aria-hidden="true">M</kbd>
                  </button>
                  <button type="button" class="icon" title={muted() ? "Unmute flight audio" : "Mute flight audio"}
                    onClick={toggleMute} aria-label={muted() ? "Unmute audio" : "Mute audio"}>
                    <Icon path={muted() ? ICON_MUTE : ICON_SOUND} />
                  </button>
                  <button type="button" class="icon" title="Take photo (P)" onClick={requestScreenshot} aria-label="Take screenshot">
                    <Icon path={ICON_CAMERA} />
                  </button>
                  <button type="button" title="Share exact location & view" onClick={openShareModal} aria-label="Share view">
                    <Icon path={ICON_SHARE} />
                    Share
                  </button>
                  <Show when={!isTouch()}>
                    <button type="button" class="icon keymap" title="Controls (?)" aria-expanded={help() ? "true" : "false"} aria-label="Controls"
                      onClick={() => setHelp(!help())}>?</button>
                  </Show>
                </nav>
              </Show>

              <Show when={help()}>
                <aside class="help" aria-label="Controls">
                  <button type="button" class="close" aria-label="Close controls" onClick={() => setHelp(false)}><Icon path="m6 6 12 12M18 6 6 18" /></button>
                  <h2>Controls</h2>
                  <For each={read().mapOpen ? mapShortcuts : flightShortcuts}>
                    {([label, keys]) => <div>{label}<kbd>{keys}</kbd></div>}
                  </For>
                </aside>
              </Show>
              <div class="notice" role="status">{notice()}</div>
            </Show>
            <Show when={shareModal()}>
              {(s) => (
                <div class="share-backdrop" role="dialog" aria-modal="true" aria-label="Share view"
                  onPointerDown={(ev) => { if (ev.target === ev.currentTarget) closeShare(); }}>
                  <section class="share-modal" onPointerDown={(ev) => ev.stopPropagation()}>
                    <div class="share-head">
                      <div>
                        <h2>{s().name}</h2>
                        <div class="share-sub">Paused · Exact location &amp; camera angle</div>
                      </div>
                      <button type="button" class="close" aria-label="Close share modal" onClick={closeShare}>
                        <Icon path="m6 6 12 12M18 6 6 18" />
                      </button>
                    </div>
                    <div class="share-preview">
                      <img src={s().previewUrl} alt={`Captured view of ${s().name}`} />
                    </div>
                    <div class="share-downloads" role="group" aria-label="Download image">
                      <button type="button" class="share-dl" onClick={() => downloadResolution(s().width, s().height, `Native (${s().width}×${s().height})`)}>
                        <span>Native</span>
                        <small>{s().width}×{s().height}</small>
                      </button>
                      <button type="button" class="share-dl" onClick={() => downloadResolution(3840, 2160, "4K (3840×2160)")}>
                        <span>4K</span>
                        <small>3840×2160</small>
                      </button>
                      <button type="button" class="share-dl" onClick={() => downloadResolution(1920, 1080, "1080p (1920×1080)")}>
                        <span>1080p</span>
                        <small>1920×1080</small>
                      </button>
                      <button type="button" class="share-dl" onClick={() => downloadResolution(1200, 630, "Social (1200×630)")}>
                        <span>Social</span>
                        <small>1200×630</small>
                      </button>
                    </div>
                    <div class="share-link-row">
                      <div class="share-url" title={s().url}>{s().url}</div>
                      <button type="button" class="share-copy" onClick={copyShareUrl}>
                        <Icon path={ICON_SHARE} />
                        {s().copied ? "Copied" : "Copy link"}
                      </button>
                      <Show when={isTouch() && typeof navigator.share === "function"}>
                        <button type="button" class="share-copy" onClick={nativeShareUrl}>
                          Share…
                        </button>
                      </Show>
                    </div>
                  </section>
                </div>
              )}
            </Show>
          </div>
        )}
      </Show>
    </main>
  );
}
