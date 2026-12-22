// Pure zero-dependency vanilla DOM "invisible UI" HUD for Helm & Hull.
// Renders clean loading screen, title screen, minimal 1v1 | 4v4 toggle,
// touch thumb ring, delayed fade-in postgame banner, and diagnostic error view.

import type { TouchFeedbackState } from "../host/controls";

export type HudGameMode = "duel" | "fleet";
export type HudSessionState = "Loading" | "Ready" | "Playing" | "Ended" | "Failed";
export type HudMatchOutcome = "victory" | "defeat" | "draw";

export interface HudUiCallbacks {
  readonly onSelectMode: (mode: HudGameMode) => void;
  readonly onStart: () => void;
  readonly onPlayAgain: () => void;
}

export interface HudUiOptions {
  readonly root: HTMLElement;
  readonly callbacks: HudUiCallbacks;
}

export interface HudSessionExtra {
  readonly outcome?: HudMatchOutcome;
  readonly detail?: string;
  readonly revealOverlay?: boolean;
}

export interface HudUiHandle {
  readonly stage: HTMLDivElement;
  readonly canvas: HTMLCanvasElement;
  setLoadingStage(text: string): void;
  setSessionState(state: HudSessionState, opts?: HudSessionExtra): void;
  setMode(mode: HudGameMode): void;
  setTouchFeedback(state: TouchFeedbackState): void;
  flashToast(msg: string): void;
  dispose(): void;
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  cssText: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.style.cssText = cssText;
  if (text !== undefined) node.textContent = text;
  return node;
}

function makeButton(cssText: string, text: string, title?: string): HTMLButtonElement {
  const btn = el("button", cssText, text);
  btn.type = "button";
  if (title !== undefined) btn.title = title;
  return btn;
}

function applyModeStyle(btn: HTMLButtonElement, active: boolean): void {
  btn.style.color = active ? "#f5c278" : "#d8e0e8";
  btn.style.opacity = active ? "1" : "0.62";
  btn.style.borderBottom = active ? "1.5px solid #f5c278" : "1.5px solid transparent";
  btn.setAttribute("aria-pressed", active ? "true" : "false");
}

export function createHudUi(opts: HudUiOptions): HudUiHandle {
  const { root, callbacks } = opts;
  root.textContent = "";

  const stage = el(
    "div",
    "position:relative;width:100vw;height:100dvh;overflow:hidden;background:#08121c;touch-action:none;",
  );
  const canvas = el("canvas", "display:block;width:100%;height:100%;");
  canvas.setAttribute("aria-label", "Helm & Hull Storm Naval Combat");
  stage.appendChild(canvas);

  // Minimal top-right 1v1 | 4v4 mode toggle
  const toolbar = el(
    "div",
    "position:fixed;top:calc(env(safe-area-inset-top, 0px) + 12px);right:calc(env(safe-area-inset-right, 0px) + 14px);display:flex;gap:8px;align-items:center;z-index:20;opacity:0.7;font-size:12px;letter-spacing:0.12em;text-transform:uppercase;",
  );
  toolbar.dataset.uiOverlay = "true";

  const btnCss =
    "background:transparent;border:none;border-bottom:1.5px solid transparent;color:#d8e0e8;cursor:pointer;padding:4px 4px;text-shadow:0 1px 6px rgba(0,0,0,0.88);font:inherit;";
  const duelBtn = makeButton(btnCss, "1v1", "1v1 Duel");
  const sep = el("span", "opacity:0.35;pointer-events:none;", "|");
  const squadBtn = makeButton(btnCss, "4v4", "4v4 Squadron Battle");
  toolbar.append(duelBtn, sep, squadBtn);
  stage.appendChild(toolbar);

  const touchOuter = el(
    "div",
    "display:none;position:fixed;width:76px;height:76px;border-radius:50%;border:1.5px solid rgba(244,239,228,0.28);pointer-events:none;z-index:10;",
  );
  const touchInner = el(
    "div",
    "display:none;position:fixed;width:32px;height:32px;border-radius:50%;background:rgba(245,194,120,0.24);border:1px solid rgba(245,194,120,0.52);pointer-events:none;z-index:11;",
  );
  stage.append(touchOuter, touchInner);

  // Loading + Title overlay with smooth backdrop fade into the live ocean
  const titleOverlay = el(
    "div",
    "position:fixed;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;cursor:default;text-align:center;padding:24px;z-index:15;background:#08121c;transition:background-color 420ms ease, opacity 320ms ease;",
  );
  titleOverlay.dataset.uiOverlay = "true";
  const titleHead = el(
    "div",
    "font-size:clamp(26px, 5vw, 48px);font-weight:600;letter-spacing:0.24em;text-shadow:0 3px 22px rgba(0,0,0,0.85);",
    "HELM & HULL",
  );
  const loadingSpinner = el(
    "div",
    "width:22px;height:22px;margin-top:18px;border-radius:50%;border:2px solid rgba(244,239,228,0.18);border-top-color:#f5c278;animation:hh-spin 0.85s linear infinite;",
  );
  const titleSub = el(
    "div",
    "margin-top:12px;font-size:12px;letter-spacing:0.18em;text-transform:uppercase;opacity:0.78;text-shadow:0 2px 12px rgba(0,0,0,0.9);",
    "Initializing WebGPU...",
  );
  titleOverlay.append(titleHead, loadingSpinner, titleSub);

  // Delayed smooth fade-in End / Play Again overlay
  const endOverlay = el(
    "div",
    "position:fixed;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:24px;z-index:15;background:rgba(8,18,28,0.34);opacity:0;pointer-events:none;transition:opacity 650ms ease;",
  );
  endOverlay.dataset.uiOverlay = "true";
  const endTitle = el(
    "div",
    "font-size:clamp(30px, 6vw, 56px);font-weight:700;letter-spacing:0.26em;text-shadow:0 3px 24px rgba(0,0,0,0.9);",
    "",
  );
  const endDetail = el(
    "div",
    "display:none;margin-top:10px;font-size:12px;letter-spacing:0.12em;text-transform:uppercase;color:#d8e0e8;opacity:0.86;text-shadow:0 1px 8px rgba(0,0,0,0.9);",
    "",
  );
  const playAgainBtn = makeButton(
    "margin-top:22px;padding:10px 24px;background:rgba(12,24,36,0.82);color:#f4efe4;border:1px solid rgba(245,194,120,0.58);border-radius:4px;cursor:pointer;font:inherit;font-size:13px;letter-spacing:0.18em;text-transform:uppercase;text-shadow:0 1px 6px rgba(0,0,0,0.85);",
    "Play Again",
  );
  endOverlay.append(endTitle, endDetail, playAgainBtn);

  const toastEl = el(
    "div",
    "display:none;position:fixed;bottom:calc(env(safe-area-inset-bottom, 0px) + 16px);left:50%;transform:translateX(-50%);font-size:12px;letter-spacing:0.08em;color:#f5c278;text-shadow:0 1px 8px rgba(0,0,0,0.95);pointer-events:none;z-index:25;",
  );
  const errorOverlay = el(
    "div",
    "display:none;position:fixed;inset:0;flex-direction:column;align-items:center;justify-content:center;padding:24px;text-align:center;color:#f2a090;font-size:14px;line-height:1.5;background:rgba(8,18,28,0.92);z-index:30;",
  );
  const errorHeading = el(
    "div",
    "font-size:16px;font-weight:600;letter-spacing:0.18em;text-transform:uppercase;color:#f4efe4;margin-bottom:10px;",
    "WebGPU Session Halted",
  );
  const errorMsg = el("div", "max-width:520px;color:#f2a090;", "");
  errorOverlay.append(errorHeading, errorMsg);

  stage.append(titleOverlay, endOverlay, toastEl, errorOverlay);
  root.appendChild(stage);

  let toastTimer: ReturnType<typeof setTimeout> | null = null;
  let currentState: HudSessionState = "Loading";
  let disposed = false;

  const onDuel = (): void => callbacks.onSelectMode("duel");
  const onSquad = (): void => callbacks.onSelectMode("fleet");
  const onStart = (): void => { if (currentState === "Ready") callbacks.onStart(); };
  const onPlayAgain = (): void => callbacks.onPlayAgain();

  duelBtn.addEventListener("click", onDuel);
  squadBtn.addEventListener("click", onSquad);
  titleOverlay.addEventListener("click", onStart);
  playAgainBtn.addEventListener("click", onPlayAgain);

  const hideEndOverlay = (): void => {
    endOverlay.style.opacity = "0";
    endOverlay.style.pointerEvents = "none";
  };

  const setMode = (mode: HudGameMode): void => {
    applyModeStyle(duelBtn, mode === "duel");
    applyModeStyle(squadBtn, mode === "fleet");
  };

  const setLoadingStage = (text: string): void => {
    if (disposed || currentState !== "Loading") return;
    titleSub.textContent = text;
  };

  const setSessionState = (state: HudSessionState, extra?: HudSessionExtra): void => {
    currentState = state;
    errorOverlay.style.display = state === "Failed" ? "flex" : "none";
    if (state === "Failed") {
      errorMsg.textContent = extra?.detail ?? "Initialization failed.";
      titleOverlay.style.display = "none";
      hideEndOverlay();
      return;
    }
    if (state === "Loading") {
      titleOverlay.style.display = "flex";
      titleOverlay.style.background = "#08121c";
      titleOverlay.style.cursor = "default";
      loadingSpinner.style.display = "block";
      titleSub.textContent = extra?.detail ?? "Initializing WebGPU...";
      hideEndOverlay();
      return;
    }
    if (state === "Ready") {
      titleOverlay.style.display = "flex";
      titleOverlay.style.background = "rgba(8,18,28,0.18)";
      titleOverlay.style.cursor = "pointer";
      loadingSpinner.style.display = "none";
      titleSub.textContent = "Tap or Press Any Key";
      hideEndOverlay();
      return;
    }
    if (state === "Ended") {
      titleOverlay.style.display = "none";
      const outcome = extra?.outcome ?? "draw";
      endTitle.textContent = outcome === "victory" ? "VICTORY" : outcome === "defeat" ? "DEFEAT" : "DRAW";
      endTitle.style.color = outcome === "victory" ? "#f5c278" : outcome === "defeat" ? "#e87868" : "#d8e0e8";
      const hasDetail = extra?.detail !== undefined && extra.detail.length > 0;
      endDetail.textContent = hasDetail ? (extra.detail ?? "") : "";
      endDetail.style.display = hasDetail ? "block" : "none";
      if (extra?.revealOverlay === true) {
        endOverlay.style.opacity = "1";
        endOverlay.style.pointerEvents = "auto";
      } else {
        hideEndOverlay();
      }
      return;
    }
    titleOverlay.style.display = "none";
    hideEndOverlay();
  };

  const setTouchFeedback = (st: TouchFeedbackState): void => {
    const vis = st.active ? "block" : "none";
    touchOuter.style.display = vis;
    touchInner.style.display = vis;
    if (!st.active) return;
    touchOuter.style.left = `${st.originX - 38}px`;
    touchOuter.style.top = `${st.originY - 38}px`;
    touchInner.style.left = `${st.x - 16}px`;
    touchInner.style.top = `${st.y - 16}px`;
  };

  const flashToast = (msg: string): void => {
    if (disposed) return;
    toastEl.textContent = msg;
    toastEl.style.display = "block";
    if (toastTimer !== null) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.style.display = "none";
      toastTimer = null;
    }, 1800);
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    if (toastTimer !== null) clearTimeout(toastTimer);
    toastTimer = null;
    duelBtn.removeEventListener("click", onDuel);
    squadBtn.removeEventListener("click", onSquad);
    titleOverlay.removeEventListener("click", onStart);
    playAgainBtn.removeEventListener("click", onPlayAgain);
    root.textContent = "";
  };

  setMode("duel");
  setSessionState("Loading");

  return {
    stage, canvas, setLoadingStage, setSessionState, setMode, setTouchFeedback, flashToast, dispose,
  };
}
