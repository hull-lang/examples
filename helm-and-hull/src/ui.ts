// Pure zero-dependency vanilla DOM "invisible UI" HUD for Helm & Hull.
// Renders title screen, 1v1 / 16v16 / Online toggles, honest NN vs Scripted badge,
// live online sync status, touch thumb ring, postgame banner, and diagnostic error view.

import type { CaptainPolicyMode } from "../ai/policy";
import type { TouchFeedbackState } from "../host/controls";
import type { SyncState } from "../net/client";

export type HudGameMode = "duel" | "fleet" | "online";
export type HudSessionState = "Loading" | "Ready" | "Playing" | "Ended" | "Failed";
export type HudMatchOutcome = "victory" | "defeat" | "draw";

export interface HudOnlineStatus {
  readonly state: SyncState;
  readonly slot: number;
  readonly rttP50Ms: number;
  readonly rttSamples: number;
  readonly rollbacks: number;
  readonly detail: string | null;
}

export interface HudUiCallbacks {
  readonly onSelectMode: (mode: HudGameMode) => void;
  readonly onToggleAi: () => void;
  readonly onStart: () => void;
  readonly onPlayAgain: () => void;
  readonly onCaptureFeltBad?: () => void;
}

export interface HudUiOptions {
  readonly root: HTMLElement;
  readonly showDevPin: boolean;
  readonly callbacks: HudUiCallbacks;
}

export interface HudUiHandle {
  readonly stage: HTMLDivElement;
  readonly canvas: HTMLCanvasElement;
  setSessionState(
    state: HudSessionState,
    opts?: { readonly outcome?: HudMatchOutcome; readonly detail?: string },
  ): void;
  setMode(mode: HudGameMode): void;
  setAiMode(mode: CaptainPolicyMode, nnLoaded: boolean): void;
  setOnlineStatus(status: HudOnlineStatus | null): void;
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
  btn.style.opacity = active ? "1" : "0.68";
  btn.style.borderBottom = active ? "1.5px solid #f5c278" : "1.5px solid transparent";
  btn.setAttribute("aria-pressed", active ? "true" : "false");
}

function formatOnlineLabel(st: HudOnlineStatus): string {
  const slotTag = st.state === "Synced" || st.state === "Ended" ? `P${st.slot + 1}` : "--";
  const rttTag = st.rttSamples > 0 ? ` ${Math.round(st.rttP50Ms)}ms` : "";
  const rbTag = st.rollbacks > 0 ? ` rb:${st.rollbacks}` : "";
  const extra = st.detail !== null && st.detail.length > 0 ? ` · ${st.detail}` : "";
  return `ONLINE ${st.state.toUpperCase()} · ${slotTag}${rttTag}${rbTag}${extra}`;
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

  const toolbar = el(
    "div",
    "position:fixed;top:calc(env(safe-area-inset-top, 0px) + 12px);right:calc(env(safe-area-inset-right, 0px) + 14px);display:flex;gap:10px;align-items:center;z-index:20;opacity:0.62;font-size:12px;letter-spacing:0.1em;text-transform:uppercase;",
  );
  toolbar.dataset.uiOverlay = "true";

  const btnCss =
    "background:transparent;border:none;border-bottom:1.5px solid transparent;color:#d8e0e8;cursor:pointer;padding:4px 4px;text-shadow:0 1px 6px rgba(0,0,0,0.88);font:inherit;";
  const duelBtn = makeButton(btnCss, "1v1");
  const fleetBtn = makeButton(btnCss, "16v16");
  const onlineBtn = makeButton(btnCss, "Online", "Connect to WebSocket duel room (?ws=...)");
  const aiBtn = makeButton(`${btnCss}margin-left:4px;color:#c4d0da;`, "Scripted", "Scripted Broadside");
  toolbar.append(duelBtn, fleetBtn, onlineBtn, aiBtn);

  const pinBtn = opts.showDevPin
    ? makeButton(`${btnCss}color:#f5c278;`, "Pin", "Capture Felt Bad snapshot (F)")
    : null;
  if (pinBtn !== null) toolbar.appendChild(pinBtn);
  stage.appendChild(toolbar);

  const statusPill = el(
    "div",
    "display:none;position:fixed;top:calc(env(safe-area-inset-top, 0px) + 14px);left:calc(env(safe-area-inset-left, 0px) + 16px);font-size:11px;letter-spacing:0.1em;text-transform:uppercase;color:#d8e4ef;text-shadow:0 1px 6px rgba(0,0,0,0.92);pointer-events:none;z-index:20;opacity:0.78;",
  );
  const touchOuter = el(
    "div",
    "display:none;position:fixed;width:76px;height:76px;border-radius:50%;border:1.5px solid rgba(244,239,228,0.28);pointer-events:none;z-index:10;",
  );
  const touchInner = el(
    "div",
    "display:none;position:fixed;width:32px;height:32px;border-radius:50%;background:rgba(245,194,120,0.24);border:1px solid rgba(245,194,120,0.52);pointer-events:none;z-index:11;",
  );
  stage.append(statusPill, touchOuter, touchInner);

  const titleOverlay = el(
    "div",
    "position:fixed;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;cursor:pointer;text-align:center;padding:24px;z-index:15;",
  );
  titleOverlay.dataset.uiOverlay = "true";
  const titleHead = el(
    "div",
    "font-size:clamp(26px, 5vw, 48px);font-weight:600;letter-spacing:0.24em;text-shadow:0 3px 22px rgba(0,0,0,0.85);",
    "HELM & HULL",
  );
  const titleSub = el(
    "div",
    "margin-top:14px;font-size:13px;letter-spacing:0.18em;text-transform:uppercase;opacity:0.78;text-shadow:0 2px 12px rgba(0,0,0,0.9);",
    "Loading Fleet...",
  );
  titleOverlay.append(titleHead, titleSub);

  const endOverlay = el(
    "div",
    "display:none;position:fixed;inset:0;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:24px;z-index:15;background:rgba(8,18,28,0.28);",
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
    "margin-top:20px;padding:10px 22px;background:rgba(12,24,36,0.78);color:#f4efe4;border:1px solid rgba(245,194,120,0.58);border-radius:4px;cursor:pointer;font:inherit;font-size:13px;letter-spacing:0.18em;text-transform:uppercase;text-shadow:0 1px 6px rgba(0,0,0,0.85);",
    "Play Again",
  );
  endOverlay.append(endTitle, endDetail, playAgainBtn);

  const toastEl = el(
    "div",
    "display:none;position:fixed;bottom:calc(env(safe-area-inset-bottom, 0px) + 16px);left:50%;transform:translateX(-50%);font-size:12px;letter-spacing:0.08em;color:#f5c278;text-shadow:0 1px 8px rgba(0,0,0,0.95);pointer-events:none;z-index:25;",
  );
  const errorOverlay = el(
    "div",
    "display:none;position:fixed;inset:0;flex-direction:column;align-items:center;justify-content:center;padding:24px;text-align:center;color:#f2a090;font-size:14px;line-height:1.5;background:rgba(8,18,28,0.9);z-index:30;",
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
  let disposed = false;

  const onDuel = (): void => callbacks.onSelectMode("duel");
  const onFleet = (): void => callbacks.onSelectMode("fleet");
  const onOnline = (): void => callbacks.onSelectMode("online");
  const onAi = (): void => callbacks.onToggleAi();
  const onPin = (): void => callbacks.onCaptureFeltBad?.();
  const onStart = (): void => callbacks.onStart();
  const onPlayAgain = (): void => callbacks.onPlayAgain();

  duelBtn.addEventListener("click", onDuel);
  fleetBtn.addEventListener("click", onFleet);
  onlineBtn.addEventListener("click", onOnline);
  aiBtn.addEventListener("click", onAi);
  pinBtn?.addEventListener("click", onPin);
  titleOverlay.addEventListener("click", onStart);
  playAgainBtn.addEventListener("click", onPlayAgain);

  const setMode = (mode: HudGameMode): void => {
    applyModeStyle(duelBtn, mode === "duel");
    applyModeStyle(fleetBtn, mode === "fleet");
    applyModeStyle(onlineBtn, mode === "online");
    aiBtn.style.display = mode === "online" ? "none" : "inline-block";
  };

  const setAiMode = (mode: CaptainPolicyMode, nnLoaded: boolean): void => {
    const isNn = mode === "nn" && nnLoaded;
    aiBtn.textContent = isNn ? "NN" : "Scripted";
    aiBtn.style.color = isNn ? "#f5c278" : "#c4d0da";
    aiBtn.title = isNn
      ? "Wasm SIMD128 Neural Captain active (click for Scripted)"
      : nnLoaded
        ? "Scripted Broadside active (click for NN)"
        : "Scripted Broadside active (Wasm SIMD NN unavailable)";
  };

  const setSessionState = (
    state: HudSessionState,
    extra?: { readonly outcome?: HudMatchOutcome; readonly detail?: string },
  ): void => {
    errorOverlay.style.display = state === "Failed" ? "flex" : "none";
    if (state === "Failed") {
      errorMsg.textContent = extra?.detail ?? "Initialization failed.";
      titleOverlay.style.display = "none";
      endOverlay.style.display = "none";
      return;
    }
    if (state === "Loading" || state === "Ready") {
      titleSub.textContent = state === "Loading" ? "Loading Fleet..." : "Tap or Press Any Key";
      titleOverlay.style.display = "flex";
      endOverlay.style.display = "none";
      return;
    }
    if (state === "Ended") {
      const outcome = extra?.outcome ?? "draw";
      endTitle.textContent = outcome === "victory" ? "VICTORY" : outcome === "defeat" ? "DEFEAT" : "DRAW";
      endTitle.style.color = outcome === "victory" ? "#f5c278" : outcome === "defeat" ? "#e87868" : "#d8e0e8";
      const hasDetail = extra?.detail !== undefined && extra.detail.length > 0;
      endDetail.textContent = hasDetail ? (extra.detail ?? "") : "";
      endDetail.style.display = hasDetail ? "block" : "none";
      titleOverlay.style.display = "none";
      endOverlay.style.display = "flex";
      return;
    }
    titleOverlay.style.display = "none";
    endOverlay.style.display = "none";
  };

  const setOnlineStatus = (status: HudOnlineStatus | null): void => {
    if (status === null) {
      statusPill.style.display = "none";
      return;
    }
    statusPill.textContent = formatOnlineLabel(status);
    statusPill.style.color =
      status.state === "Desynced" || status.state === "Closed"
        ? "#f2a090"
        : status.state === "Synced"
          ? "#a8e6cf"
          : "#f5c278";
    statusPill.style.display = "block";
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
    fleetBtn.removeEventListener("click", onFleet);
    onlineBtn.removeEventListener("click", onOnline);
    aiBtn.removeEventListener("click", onAi);
    pinBtn?.removeEventListener("click", onPin);
    titleOverlay.removeEventListener("click", onStart);
    playAgainBtn.removeEventListener("click", onPlayAgain);
    root.textContent = "";
  };

  setMode("duel");
  setAiMode("scripted", false);
  setSessionState("Loading");

  return {
    stage, canvas, setSessionState, setMode, setAiMode, setOnlineStatus, setTouchFeedback, flashToast, dispose,
  };
}
