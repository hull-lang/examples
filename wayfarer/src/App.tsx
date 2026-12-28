import { createFixedStepLoop, createGpuContext } from "@hull-lang/sdk";
import { createHullStage } from "@hull-lang/sdk/solid";
import { createSignal, For, onCleanup, Show } from "solid-js";
import { createWayfarerAudio } from "./audio";
import { HULL_VERSION } from "./compute";
import { createWayfarer } from "./engine";
import { detectIsMobile } from "./graphics";
import {
  connectControls,
  inspectChartNode,
  instruments,
  projectSystemPips,
  sectorSignature,
  type SectorPreview,
} from "./navigation";
import { createProgramStreaming, type HullProgram } from "./sim/main.hull?wasm";

const flightShortcuts = [
  ["Steer 360°", "Drag / Click"],
  ["Move & strafe", "W A S D"],
  ["Boost", "Shift"],
  ["Brake", "Space"],
  ["Lock target", "Click / Tab"],
  ["Scan system", "C"],
  ["Galaxy Map", "M"],
  ["Photo mode", "H"],
  ["Reset to origin", "R"],
];

const mapShortcuts = [
  ["Orbit 360°", "Drag"],
  ["Pan", "Space + Drag"],
  ["Zoom", "Scroll / Pinch"],
  ["Move", "W A S D"],
  ["Inspect / warp", "Click / Double-click"],
  ["Close map", "M / Esc"],
];

const isNarrow = () => window.innerWidth <= 640;
const detectTouch = () =>
  Boolean(window.matchMedia?.("(pointer: coarse)")?.matches) || (navigator.maxTouchPoints ?? 0) > 0;
const STICK_RADIUS = 38;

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
  const audio = createWayfarerAudio();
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
    if (ev.code !== "KeyH" || ev.ctrlKey || ev.altKey || ev.metaKey || ev.repeat) return;
    if (ev.target instanceof HTMLInputElement || !activeProg) return;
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
        prog.tables.Flight.photo[0] = Number(photo());
        const flight = await createWayfarer(ctx, prog, signal, (progress, phase) => {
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
        );
        const { workgroup, items } = flight.tune;
        const backend = flight.route.backend === "wasm" ? "Wasm" : "WebGPU";
        setTune(`@tune ${workgroup} × ${items} · ${backend} chart · FFT Ocean`);

        let nextUpdate = 0;
        let nextAudio = 0;
        let nextPips = 0;
        let measuredSince = performance.now();
        let presented = 0;
        let fps = "— FPS";
        const audioState = {
          speed: 0, height: 0, warp: 0, supercruise: 0, cruisePulse: 0,
          scanPulse: 0, submerged: 0, splash: 0, mapOpen: false,
        };
        const loop = createFixedStepLoop({
          hz: 120,
          step: (dt) => {
            controls?.tick(dt);
            prog.actions.step(dt);
          },
          render: ({ stepsRan, dt }) => {
            if (signal.aborted || ctx.disposed || stepsRan === 0) return;
            try {
              flight.frame(ctx.getCurrentView(), stepsRan * dt);
              const now = performance.now();
              if (now >= nextPips) {
                nextPips = now + 33;
                syncPips();
              }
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
              if (location.search !== data.query || location.hash !== "") {
                history.replaceState(null, "", location.pathname + data.query);
              }
              setHud(data);
              const gpuMs = (flight.timer.getPassUs().totalUs ?? 0) / 1000;
              setTelemetry(fps + (flight.timer.supported ? " · " + gpuMs.toFixed(1) + " ms" : ""));
            } catch (error) {
              fallback(error);
            }
          },
        });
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
    { onError: (error) => console.error("Wayfarer", error) },
  );

  async function copyLink() {
    try {
      await navigator.clipboard.writeText(location.href);
      notify("World link copied");
    } catch {
      notify("Copy the world link from the address bar");
    }
  }

  return (
    <main>
      <canvas ref={canvasEl} tabindex="0" aria-label="Wayfarer flight. Drag to steer 360 degrees, WASD to move, Shift to boost, Space to brake, M for Galaxy Map, or H for photo mode." />
      <Show when={stage.status() === "loading"}>
        <div role="status" class="start" aria-live="polite">
          <div class="start-veil" aria-hidden="true" />
          <div class="start-card">
            <svg class="start-orbit" viewBox="0 0 64 64" width="52" height="52" fill="none" aria-hidden="true">
              <circle cx="32" cy="32" r="24" stroke="rgba(243,252,255,0.12)" stroke-width="1" />
              <path d="M32 8a24 24 0 0 1 20.8 12" stroke="var(--mint)" stroke-width="1.5" stroke-linecap="round" />
              <circle cx="32" cy="32" r="3.5" fill="var(--mint)" />
            </svg>
            <div class="start-title">Wayfarer</div>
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
          <h1>Wayfarer</h1>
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
                  <button type="button" class={restoreHint() ? "restore shown" : "restore"} aria-label="Exit photo mode"
                    onClick={() => setPhoto(false)}>
                    <kbd>H</kbd>Show HUD
                  </button>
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
                                transform: `translate(${current().screenX}px,${current().screenY}px)`,
                                "--bearing": current().rotation + "rad",
                                "--visibility": String(0.25 + 0.56 * Math.cos(current().offAxisAngle) ** 4),
                              }}>
                              <Show when={current().onScreen}>
                                <Show when={current().labelY}>
                                  <span class="pip-label" style={{
                                    transform: `translate(${current().labelX - current().screenX}px,${current().labelY - current().screenY}px)`,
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
                  <div class="touch-row">
                    <button
                      type="button"
                      class="touch-scan"
                      aria-label="Scan system"
                      onPointerDown={(ev) => ev.stopPropagation()}
                      onClick={() => controls?.command("scan")}
                    >
                      <Icon path="M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20Zm0 4a6 6 0 1 0 0 12 6 6 0 0 0 0-12Zm0 4a2 2 0 1 0 0 4 2 2 0 0 0 0-4Z" />
                      Scan
                    </button>
                    <button
                      type="button"
                      class="touch-map"
                      aria-label="Galaxy Map"
                      onPointerDown={(ev) => ev.stopPropagation()}
                      onClick={() => { clearTouch(); controls?.command("map"); }}
                    >
                      <Icon path="M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20ZM2 12h20M12 2a15 15 0 0 1 0 20M12 2a15 15 0 0 0 0 20" />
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
                    <Icon path="M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20ZM2 12h20M12 2a15 15 0 0 1 0 20M12 2a15 15 0 0 0 0 20" />
                    Map<kbd aria-hidden="true">M</kbd>
                  </button>
                  <button type="button" class="icon" title={muted() ? "Unmute flight audio" : "Mute flight audio"}
                    onClick={toggleMute} aria-label={muted() ? "Unmute audio" : "Mute audio"}>
                    <Icon path={muted()
                      ? "M11 5 6 9H2v6h4l5 4V5Zm11 4-6 6m0-6 6 6"
                      : "M11 5 6 9H2v6h4l5 4V5Zm4.5 3.5a5 5 0 0 1 0 7m3-10a9 9 0 0 1 0 13"} />
                  </button>
                  <button type="button" class="icon" title="Copy a link to this world" onClick={copyLink} aria-label="Copy link">
                    <Icon path="M10 14a4 4 0 0 0 6 0l4-4a4.2 4.2 0 0 0-6-6l-2 2m2 4a4 4 0 0 0-6 0l-4 4a4.2 4.2 0 0 0 6 6l2-2" />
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
          </div>
        )}
      </Show>
    </main>
  );
}
