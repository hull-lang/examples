import { createGpuContext } from "@hull-lang/sdk";
import { createHullStage } from "@hull-lang/sdk/solid";
import { createSignal, Show } from "solid-js";
import { createProgramStreaming, type HullPerfStats } from "./cosmos.hull?wasm";
import { createCosmos } from "./engine";
import { formatScale, powerOfTen, realmName } from "./scale";

declare global {
  interface Window {
    __hullPerf?: () => HullPerfStats;
  }
}

const FIRST_DECADE = -11;
const DECADES = Array.from({ length: 39 }, (_, i) => FIRST_DECADE + i);
const DECADE_PX = 104;
const HUD_MS = 45;
const IS_TOUCH = typeof window !== "undefined" && window.matchMedia("(pointer: coarse)").matches;

/** Log ruler: a tall tick per decade, a middle tick at 5, short ticks between. */
const TICKS = DECADES.map((_, d) =>
  [1, 2, 3, 4, 5, 6, 7, 8, 9]
    .map((n) => `M${((d + Math.log10(n)) * DECADE_PX).toFixed(1)} 0v${n === 1 ? 13 : n === 5 ? 8 : 5}`)
    .join(""),
).join("");

/** Written by input handlers, read by the frame loop. */
interface Input {
  yaw: number;
  pitch: number;
  scrub: number;
  held: boolean;
  paused: boolean;
  restart: boolean;
  ptrX: number;
  ptrY: number;
  ptrOn: boolean;
  ptrDown: boolean;
  pulseFire: boolean;
  pulseX: number;
  pulseY: number;
}

export function App() {
  let canvasEl: HTMLCanvasElement | undefined;
  const input: Input = {
    yaw: 0,
    pitch: 0,
    scrub: 0,
    held: false,
    paused: true,
    restart: false,
    ptrX: 0,
    ptrY: 0,
    ptrOn: false,
    ptrDown: false,
    pulseFire: false,
    pulseX: 0,
    pulseY: 0,
  };

  const [logM, setLogM] = createSignal(FIRST_DECADE);
  const [travelling, setTravelling] = createSignal(true);
  const [signed, setSigned] = createSignal(false);
  const [playing, setPlaying] = createSignal(false);
  const [intro, setIntro] = createSignal(true);

  const dismissIntro = (): void => {
    if (intro()) setIntro(false);
  };

  const stage = createHullStage(
    () => canvasEl,
    async (canvas, { signal, fallback }) => {
      const [ctxRes, progRes] = await Promise.allSettled([
        createGpuContext(canvas, {
          signal,
          srgb: false,
          maxDpr: 2,
          powerPreference: "high-performance",
          onLost: fallback,
        }),
        createProgramStreaming(),
      ]);
      if (ctxRes.status === "rejected") {
        if (progRes.status === "fulfilled") progRes.value.dispose();
        if (!signal.aborted) fallback(ctxRes.reason);
        return;
      }
      if (progRes.status === "rejected") {
        ctxRes.value.dispose();
        if (!signal.aborted) fallback(progRes.reason);
        return;
      }
      const ctx = ctxRes.value;
      const prog = progRes.value;
      prog.actions.init();

      let cosmos;
      try {
        cosmos = await createCosmos(ctx, prog, { signal });
      } catch (err) {
        prog.dispose();
        ctx.dispose();
        if (!signal.aborted) fallback(err);
        return;
      }
      const show = cosmos;
      const director = prog.tables.Director;

      const observer = new ResizeObserver(() => {
        if (!signal.aborted && !ctx.disposed) show.resize();
      });
      observer.observe(canvas);

      let steps = 0;
      let lastHud = -HUD_MS;
      const loop = prog.createFixedLoop({
        hz: 120,
        maxSubsteps: 4,
        step: (dt) => {
          if (input.restart) {
            input.restart = false;
            director.clock[0] = 0.55;
            director.scrub[0] = 0;
          }
          director.drag_yaw[0] = input.yaw;
          director.drag_pitch[0] = input.pitch;
          director.paused[0] = input.paused || input.held ? 1 : 0;
          director.ptr_x[0] = input.ptrX;
          director.ptr_y[0] = input.ptrY;
          director.ptr_on[0] = input.ptrOn ? 1 : 0;
          director.ptr_down[0] = input.ptrDown ? 1 : 0;
          if (input.pulseFire) {
            input.pulseFire = false;
            director.pulse_x[0] = input.pulseX;
            director.pulse_y[0] = input.pulseY;
            director.pulse_fire[0] = 1;
          }
          if (input.scrub !== 0) {
            director.scrub[0] = (director.scrub[0] ?? 0) + input.scrub;
            input.scrub = 0;
          }
          prog.actions.step(dt);
          steps += 1;
        },
        render: ({ dt }) => {
          if (signal.aborted || ctx.disposed) return;
          show.frame(ctx.getCurrentView(), steps * dt);
          steps = 0;

          const now = performance.now();
          if (now - lastHud < HUD_MS) return;
          lastHud = now;
          const finale = director.finale[0] ?? 0;
          setLogM(director.log_m[0] ?? FIRST_DECADE);
          setTravelling(finale < 0.1);
          setSigned(finale > 0.9 && (director.implode[0] ?? 0) < 0.02);
        },
      });
      window.__hullPerf = () => loop.getPerfStats();
      window.addEventListener("keydown", onKeyDown);
      // Not passive: a trackpad pinch must scrub the show, not zoom the page.
      window.addEventListener("wheel", onWheel, { passive: false });
      loop.start();

      return () => {
        delete window.__hullPerf;
        window.removeEventListener("keydown", onKeyDown);
        window.removeEventListener("wheel", onWheel);
        observer.disconnect();
        loop.dispose();
        show.dispose();
        ctx.dispose();
        prog.dispose();
      };
    },
  );

  const togglePlay = (): void => {
    dismissIntro();
    input.paused = !input.paused;
    setPlaying(!input.paused);
  };

  const onKeyDown = (ev: KeyboardEvent): void => {
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    if (ev.code === "Space") {
      ev.preventDefault();
      if (!ev.repeat) togglePlay();
    } else if (ev.code === "KeyR") {
      dismissIntro();
      input.restart = true;
    } else if (ev.code === "ArrowRight" || ev.code === "ArrowUp") {
      dismissIntro();
      input.scrub += 0.7;
    } else if (ev.code === "ArrowLeft" || ev.code === "ArrowDown") {
      dismissIntro();
      input.scrub -= 0.7;
    }
  };

  const onWheel = (ev: WheelEvent): void => {
    ev.preventDefault();
    dismissIntro();
    const px = ev.deltaMode === WheelEvent.DOM_DELTA_LINE ? ev.deltaY * 32 : ev.deltaY;
    // Trackpad pinch arrives as a ctrl-wheel with small deltas.
    input.scrub += Math.max(-2.4, Math.min(2.4, px * (ev.ctrlKey ? 0.045 : 0.012)));
  };

  const grab = (ev: PointerEvent & { readonly currentTarget: Element }): boolean => {
    if (ev.pointerType !== "touch" && (!ev.isPrimary || ev.button !== 0)) return false;
    ev.currentTarget.setPointerCapture(ev.pointerId);
    return true;
  };

  let originX = 0;
  let originY = 0;
  let orbiting = false;
  const touches = new Map<number, { x: number; y: number }>();
  let touchStartX = 0;
  let touchStartY = 0;
  let touchMoved = 0;
  let touchVelY = 0;
  let lastTouchMs = 0;
  let pinchDist = 0;

  const setPointerNdc = (ev: PointerEvent): void => {
    const w = Math.max(window.innerWidth, 1);
    const h = Math.max(window.innerHeight, 1);
    input.ptrX = (ev.clientX / w) * 2 - 1;
    input.ptrY = 1 - (ev.clientY / h) * 2;
    input.ptrOn = true;
  };
  const release = (): void => {
    orbiting = false;
    input.yaw = 0;
    input.pitch = 0;
    input.held = false;
    input.ptrDown = false;
  };
  const measurePinch = (): number => {
    const pts = Array.from(touches.values());
    if (pts.length < 2) return 0;
    const a = pts[0];
    const b = pts[1];
    if (!a || !b) return 0;
    return Math.hypot(b.x - a.x, b.y - a.y);
  };

  return (
    <main class="cosmos">
      <canvas
        ref={canvasEl}
        class="stage"
        role="img"
        aria-label="A live zoom from a carbon nucleus to the observable universe"
        onPointerDown={(ev) => {
          if (!grab(ev)) return;
          setPointerNdc(ev);
          if (ev.pointerType === "touch") {
            touches.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
            if (touches.size === 1) {
              touchStartX = ev.clientX;
              touchStartY = ev.clientY;
              touchMoved = 0;
              touchVelY = 0;
              lastTouchMs = performance.now();
              input.ptrDown = false;
            } else if (touches.size === 2) {
              pinchDist = measurePinch();
            }
            return;
          }
          input.ptrDown = true;
          input.pulseX = input.ptrX;
          input.pulseY = input.ptrY;
          input.pulseFire = true;
          orbiting = true;
          originX = ev.clientX;
          originY = ev.clientY;
        }}
        onPointerMove={(ev) => {
          setPointerNdc(ev);
          if (ev.pointerType === "touch") {
            const prev = touches.get(ev.pointerId);
            if (!prev) return;
            const dx = ev.clientX - prev.x;
            const dy = ev.clientY - prev.y;
            touches.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
            if (touches.size >= 2) {
              const nextDist = measurePinch();
              if (pinchDist > 0 && nextDist > 0) {
                dismissIntro();
                input.scrub += Math.max(-2.4, Math.min(2.4, (pinchDist - nextDist) * 0.032));
              }
              pinchDist = nextDist;
              return;
            }
            touchMoved += Math.hypot(dx, dy);
            const now = performance.now();
            const dtMs = Math.max(8, now - lastTouchMs);
            lastTouchMs = now;
            if (touchMoved > 6) {
              dismissIntro();
              const delta = -dy * 0.03;
              input.scrub += Math.max(-2.4, Math.min(2.4, delta));
              touchVelY = touchVelY * 0.55 + (delta / dtMs) * 16 * 0.45;
              const driftX = (touchStartX - ev.clientX) / Math.max(window.innerWidth, 1);
              input.yaw = Math.max(-1.2, Math.min(1.2, driftX * 1.4));
            }
            return;
          }
          if (!orbiting) return;
          input.yaw = ((originX - ev.clientX) / window.innerWidth) * 3.4;
          input.pitch = ((ev.clientY - originY) / window.innerHeight) * 2;
        }}
        onPointerLeave={(ev) => {
          if (ev.pointerType !== "touch" && !orbiting) input.ptrOn = false;
        }}
        onPointerUp={(ev) => {
          if (ev.pointerType === "touch") {
            const wasSingle = touches.size === 1;
            touches.delete(ev.pointerId);
            if (touches.size < 2) pinchDist = 0;
            if (wasSingle) {
              if (touchMoved < 10 && Math.hypot(ev.clientX - touchStartX, ev.clientY - touchStartY) < 10) {
                setPointerNdc(ev);
                input.pulseX = input.ptrX;
                input.pulseY = input.ptrY;
                input.pulseFire = true;
              } else if (Math.abs(touchVelY) > 0.015) {
                // Carry natural iOS-style flick momentum into damped scrub.
                input.scrub += Math.max(-3.6, Math.min(3.6, touchVelY * 7.5));
              }
              input.yaw = 0;
              input.pitch = 0;
              input.ptrOn = false;
              touchVelY = 0;
            }
            return;
          }
          release();
        }}
        onPointerCancel={(ev) => {
          if (ev.pointerType === "touch") {
            touches.delete(ev.pointerId);
            if (touches.size === 0) {
              pinchDist = 0;
              touchVelY = 0;
              input.ptrOn = false;
              release();
            }
            return;
          }
          release();
        }}
      />

      <Show when={stage.status() === "live"}>
        <button
          type="button"
          class="playbtn"
          onClick={togglePlay}
          aria-label={playing() ? "Pause journey" : "Play journey"}
        >
          {playing() ? "pause" : "play"}
        </button>
      </Show>

      <a
        class="source"
        href="https://github.com/hull-lang/hull-cosmos"
        target="_blank"
        rel="noopener noreferrer"
        aria-label="View source on GitHub"
      >
        source
      </a>

      <div class={["loading", { off: stage.status() !== "loading" }]} role="status" aria-live="polite">
        <svg class="mark" viewBox="0 0 1000 1000" width="44" height="44" aria-hidden="true">
          <path fill="#83deff" d="M0 306Q500 555 1000 306C900 481 800 641 500 684C200 641 100 481 0 306Z" />
          <path fill="#66f8d9" d="M32 0 264 106 281 354Q168 334 56 289ZM80 545Q159 618 305 667L350 1000Q135 875 80 545Z" />
          <path fill="#789aff" d="M968 0 736 106 719 354Q832 334 944 289ZM920 545Q841 618 695 667L650 1000Q865 875 920 545Z" />
        </svg>
        <span>initializing webgpu</span>
      </div>

      <Show when={stage.status() !== "fallback"} fallback={<Fallback retry={stage.retry} />}>
        <section
          class={["scale", { off: stage.status() !== "live" || !travelling() }]}
          onPointerDown={(ev) => {
            if (!grab(ev)) return;
            dismissIntro();
            input.held = true;
            originX = ev.clientX;
          }}
          onPointerMove={(ev) => {
            if (!input.held) return;
            input.scrub += ((originX - ev.clientX) / DECADE_PX) * 1.1;
            originX = ev.clientX;
          }}
          onPointerUp={release}
          onPointerCancel={release}
        >
          <p class={["cue", { off: !intro() || stage.status() !== "live" }]}>
            {IS_TOUCH ? (
              <>Swipe to explore · Tap to blast</>
            ) : (
              <>
                Scroll to explore · <kbd>Space</kbd> to play
              </>
            )}
          </p>
          <p class="realm">{realmName(logM())}</p>
          <p class="value">
            {formatScale(logM())}
            {playing() ? " · playing" : ""}
          </p>
          <div class="ruler" aria-hidden="true">
            <div class="tape" style={{ transform: `translate3d(${(FIRST_DECADE - logM()) * DECADE_PX}px,0,0)` }}>
              <svg width={DECADES.length * DECADE_PX} height="13">
                <path d={TICKS} />
              </svg>
              {DECADES.map((decade, i) => (
                <span style={{ left: `${i * DECADE_PX}px` }}>{powerOfTen(decade)}</span>
              ))}
            </div>
          </div>
        </section>

        <footer class={["sign", { on: signed() }]}>
          <p>
            made with <strong>hull</strong>
          </p>
          <div class="links">
            <a href="https://hull-lang.org" tabindex={signed() ? 0 : -1}>
              hull-lang.org
            </a>
            <span aria-hidden="true">·</span>
            <a
              href="https://github.com/hull-lang/hull-cosmos"
              target="_blank"
              rel="noopener noreferrer"
              tabindex={signed() ? 0 : -1}
            >
              source
            </a>
          </div>
        </footer>
      </Show>
    </main>
  );
}

function Fallback(props: { readonly retry: () => void }) {
  return (
    <section class="fallback" role="alert">
      <p>This piece runs live on WebGPU, and this browser could not start it.</p>
      <p class="hint">Use a current Chrome, Edge, or Safari with hardware acceleration on.</p>
      <button type="button" onClick={() => props.retry()}>
        Try again
      </button>
    </section>
  );
}
