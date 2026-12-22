// Desktop + Mobile Touch Controls for Helm & Hull built on core/host/input_devices.
// Zero per-frame allocations; clears all pending edges on blur, visibility hidden,
// pointercancel, controller switch, or explicit resetEdges().

import {
  KeyboardState,
  PointerTracker,
  type DocumentVisibilityLike,
  type EventTargetLike,
  type KeyEventLike,
  type PointerElementLike,
  type TrackedPointer,
} from "@hull-lang/engine/core/host/input_devices";
import type { HullProgram } from "../sim.hull?wasm";

export const BTN_FIRE_PORT = 1;
export const BTN_FIRE_STBD = 2;
export const BTN_BRACE = 4;
export const BTN_RAM = 8;

const TAU = Math.PI * 2;
const PREVENT_CODES = ["Space", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"] as const;

export interface SmartBroadsideOut {
  side: -1 | 1;
  aimYaw: number;
}

export interface TouchFeedbackState {
  readonly active: boolean;
  readonly x: number;
  readonly y: number;
  readonly originX: number;
  readonly originY: number;
  readonly rudder: number;
  readonly sailNotch: 0 | 1 | 2;
  readonly aimActive: boolean;
  readonly aimSide: -1 | 0 | 1;
  readonly aimX: number;
  readonly aimY: number;
}

export interface PlayerInputSample {
  readonly rudder: number;
  readonly sailCmd: -1 | 0 | 1;
  readonly aimYaw: number;
  readonly buttons: number;
  readonly activeAimSide: -1 | 0 | 1;
}

export interface InputHostCallbacks {
  readonly onAnyGesture?: () => void;
  readonly onToggleDebug?: () => void;
  readonly onReset?: () => void;
  readonly onSelectMode?: (mode: "duel" | "fleet") => void;
  readonly onFeltBad?: () => void;
  readonly onTouchChange?: (state: TouchFeedbackState) => void;
  readonly targetWindow?: EventTargetLike | null;
  readonly targetDocument?: DocumentVisibilityLike | null;
}

export interface InputHostHandle {
  /** Reads and consumes edge-triggered actions for one fixed tick on `controlledSlot`. */
  sampleForTick(prog: HullProgram, controlledSlot: number): PlayerInputSample;
  /** Clears all pending one-shot edge latches (sail notches, broadsides, ram). */
  resetEdges(): void;
  getTouchFeedback(): TouchFeedbackState;
  isTouchDevice(): boolean;
  dispose(): void;
}

type Mutable<T> = { -readonly [K in keyof T]: T[K] };

/** O(1) angle wrapping to [-PI, PI]; non-finite inputs clamp safely to 0. */
export function wrapAngle(a: number): number {
  if (!Number.isFinite(a)) return 0;
  const r = (((a + Math.PI) % TAU) + TAU) % TAU - Math.PI;
  return r === -Math.PI ? Math.PI : r;
}

/** Zero-allocation smart broadside resolver targeting the nearest active enemy ship. */
export function resolveSmartBroadsideInto(
  prog: HullProgram,
  controlledSlot: number,
  out: SmartBroadsideOut,
): SmartBroadsideOut {
  const slot = controlledSlot & 31;
  const { Ships } = prog.tables;
  const myTeam = Ships.team[slot] ?? 0;
  const mx = Ships.x[slot] ?? 0;
  const mz = Ships.z[slot] ?? 0;
  const myYaw = Ships.yaw[slot] ?? 0;
  const rx = Math.cos(myYaw);
  const rz = -Math.sin(myYaw);

  let bestD2 = Infinity;
  let bestDx = rx;
  let bestDz = rz;
  const n = Math.min(Ships.len, 32);
  for (let i = 0; i < n; i++) {
    const s = (Ships.order[i] ?? 0) & 31;
    if (s === slot || (Ships.team[s] ?? 0) === myTeam || (Ships.status[s] ?? 2) !== 0) continue;
    const dx = (Ships.x[s] ?? 0) - mx;
    const dz = (Ships.z[s] ?? 0) - mz;
    const d2 = dx * dx + dz * dz;
    if (d2 < bestD2) {
      bestD2 = d2;
      bestDx = dx;
      bestDz = dz;
    }
  }

  out.side = bestDx * rx + bestDz * rz >= 0 ? 1 : -1;
  out.aimYaw = Math.atan2(bestDx, bestDz);
  return out;
}

function shouldIgnoreOverlayTarget(target: EventTarget | null): boolean {
  return (
    typeof Element !== "undefined" &&
    target instanceof Element &&
    target.closest("button, [data-ui-overlay]") !== null
  );
}

export function createInputHost(
  element: PointerElementLike,
  callbacks: InputHostCallbacks = {},
): InputHostHandle {
  const win = callbacks.targetWindow !== undefined ? callbacks.targetWindow : typeof window !== "undefined" ? window : null;
  const doc = callbacks.targetDocument !== undefined ? callbacks.targetDocument : typeof document !== "undefined" ? document : null;

  let pendingSailDelta = 0;
  let pendingPortShot = false;
  let pendingStbdShot = false;
  let pendingSmartShot = false;
  let pendingRam = false;
  let lastControlledSlot: number | null = null;
  let helmPointerId: number | null = null;
  let firePointerId: number | null = null;
  let helmLastNotchY = 0;
  let fireOriginX = 0;

  // Hoisted zero-allocation scratch outputs
  const smartScratch: SmartBroadsideOut = { side: 1, aimYaw: 0 };
  const sampleOut: Mutable<PlayerInputSample> = { rudder: 0, sailCmd: 0, aimYaw: 0, buttons: 0, activeAimSide: 0 };
  const touchOut: Mutable<TouchFeedbackState> = {
    active: false, x: 0, y: 0, originX: 0, originY: 0,
    rudder: 0, sailNotch: 1, aimActive: false, aimSide: 0, aimX: 0, aimY: 0,
  };

  const emitTouch = (): void => { callbacks.onTouchChange?.(touchOut); };
  const clearPendingEdges = (): void => {
    pendingSailDelta = 0;
    pendingPortShot = pendingStbdShot = pendingSmartShot = pendingRam = false;
  };
  const releasePointerSlot = (pointerId: number): boolean => {
    if (pointerId === helmPointerId) {
      helmPointerId = null; touchOut.active = false; touchOut.rudder = 0; return true;
    }
    if (pointerId === firePointerId) {
      firePointerId = null; touchOut.aimActive = false; touchOut.aimSide = 0; return true;
    }
    return false;
  };
  const clearTouchPointers = (): void => {
    const changed = (helmPointerId !== null && releasePointerSlot(helmPointerId))
      || (firePointerId !== null && releasePointerSlot(firePointerId));
    if (changed) emitTouch();
  };

  const keyboard = new KeyboardState({
    targetWindow: win,
    targetDocument: doc,
    preventDefaultCodes: PREVENT_CODES,
    onReset: clearPendingEdges,
    onKeyDown: (ev: KeyEventLike): void => {
      callbacks.onAnyGesture?.();
      if (ev.repeat) return;
      const code = ev.code;
      if (code === "KeyW" || code === "ArrowUp") pendingSailDelta += 1;
      else if (code === "KeyS" || code === "ArrowDown") pendingSailDelta -= 1;
      else if (code === "KeyQ") pendingPortShot = true;
      else if (code === "KeyE") pendingStbdShot = true;
      else if (code === "Space") pendingSmartShot = true;
      else if (code === "KeyX") pendingRam = true;
      else if (code === "KeyG") callbacks.onToggleDebug?.();
      else if (code === "KeyR") callbacks.onReset?.();
      else if (code === "Digit1") callbacks.onSelectMode?.("duel");
      else if (code === "Digit2") callbacks.onSelectMode?.("fleet");
      else if (code === "KeyF") callbacks.onFeltBad?.();
    },
  });

  const pointer = new PointerTracker({
    element,
    targetWindow: win,
    targetDocument: doc,
    shouldIgnoreTarget: shouldIgnoreOverlayTarget,
    onDown: (pt: TrackedPointer, rectWidth: number): void => {
      callbacks.onAnyGesture?.();
      if (pt.pointerType === "mouse") {
        if (pt.button === 0) pendingSmartShot = true;
        else if (pt.button === 2) pendingPortShot = true;
        return;
      }
      if (pt.x < rectWidth * 0.5 && helmPointerId === null) {
        helmPointerId = pt.id;
        helmLastNotchY = pt.y;
        touchOut.active = true; touchOut.originX = touchOut.x = pt.x; touchOut.originY = touchOut.y = pt.y; touchOut.rudder = 0;
        emitTouch();
      } else if (pt.x >= rectWidth * 0.5 && firePointerId === null) {
        firePointerId = pt.id;
        fireOriginX = pt.x;
        touchOut.aimActive = true; touchOut.aimX = pt.x; touchOut.aimY = pt.y; touchOut.aimSide = 0;
        emitTouch();
      }
    },
    onMove: (pt: TrackedPointer): void => {
      if (pt.id === helmPointerId) {
        touchOut.x = pt.x;
        touchOut.y = pt.y;
        touchOut.rudder = Math.max(-1, Math.min(1, -(pt.x - touchOut.originX) / 54));
        const notchDy = pt.y - helmLastNotchY;
        if (notchDy <= -44) { pendingSailDelta += 1; helmLastNotchY = pt.y; }
        else if (notchDy >= 44) { pendingSailDelta -= 1; helmLastNotchY = pt.y; }
        emitTouch();
      } else if (pt.id === firePointerId) {
        touchOut.aimX = pt.x;
        touchOut.aimY = pt.y;
        const dx = pt.x - fireOriginX;
        touchOut.aimSide = dx <= -22 ? -1 : dx >= 22 ? 1 : 0;
        emitTouch();
      }
    },
    onUp: (pt: TrackedPointer): void => {
      if (pt.id === firePointerId) {
        if (touchOut.aimSide === -1) pendingPortShot = true;
        else if (touchOut.aimSide === 1) pendingStbdShot = true;
        else pendingSmartShot = true;
      }
      if (releasePointerSlot(pt.id)) emitTouch();
    },
    onCancel: (pt: TrackedPointer): void => {
      if (releasePointerSlot(pt.id)) emitTouch();
      clearPendingEdges();
    },
    onReset: () => {
      clearPendingEdges();
      clearTouchPointers();
    },
  });

  const handleFocusLoss: EventListener = (): void => {
    clearPendingEdges();
    keyboard.reset();
    pointer.reset();
    clearTouchPointers();
  };
  const handleVisibilityChange: EventListener = (): void => {
    if (doc?.hidden === true) handleFocusLoss(new Event("visibilitychange"));
  };
  const handleContextMenu: EventListener = (ev: Event): void => { ev.preventDefault(); };

  win?.addEventListener("blur", handleFocusLoss);
  doc?.addEventListener("visibilitychange", handleVisibilityChange);
  element.addEventListener("contextmenu", handleContextMenu);

  let disposed = false;
  const resetEdges = (): void => {
    clearPendingEdges();
    keyboard.clearPressed();
  };

  const sampleForTick = (prog: HullProgram, controlledSlot: number): PlayerInputSample => {
    if (controlledSlot < 0 || controlledSlot >= 32) {
      resetEdges();
      sampleOut.rudder = 0; sampleOut.sailCmd = 0; sampleOut.aimYaw = 0; sampleOut.buttons = 0; sampleOut.activeAimSide = 0;
      return sampleOut;
    }

    const slot = controlledSlot & 31;
    if (lastControlledSlot !== null && lastControlledSlot !== slot) resetEdges();
    lastControlledSlot = slot;

    const sailRaw = prog.tables.Ships.sail[slot] ?? 1;
    touchOut.sailNotch = sailRaw === 0 ? 0 : sailRaw === 2 ? 2 : 1;

    const rudder = helmPointerId !== null ? touchOut.rudder : keyboard.axis(["KeyD", "ArrowRight"], ["KeyA", "ArrowLeft"]);
    let sailCmd: -1 | 0 | 1 = 0;
    if (pendingSailDelta > 0) { sailCmd = 1; pendingSailDelta -= 1; }
    else if (pendingSailDelta < 0) { sailCmd = -1; pendingSailDelta += 1; }

    const smart = resolveSmartBroadsideInto(prog, slot, smartScratch);
    const myYaw = prog.tables.Ships.yaw[slot] ?? 0;
    let buttons = 0;
    let aimYaw = smart.aimYaw;
    let activeAimSide: -1 | 0 | 1 = touchOut.aimSide !== 0 ? touchOut.aimSide : smart.side;

    if (pendingPortShot || keyboard.isDown("KeyQ")) {
      buttons |= BTN_FIRE_PORT; activeAimSide = -1; aimYaw = wrapAngle(myYaw - Math.PI * 0.5);
    }
    if (pendingStbdShot || keyboard.isDown("KeyE")) {
      buttons |= BTN_FIRE_STBD; activeAimSide = 1; aimYaw = wrapAngle(myYaw + Math.PI * 0.5);
    }
    if (pendingSmartShot || keyboard.isDown("Space")) {
      buttons |= smart.side === -1 ? BTN_FIRE_PORT : BTN_FIRE_STBD; activeAimSide = smart.side; aimYaw = smart.aimYaw;
    }
    if (keyboard.isDown("ShiftLeft") || keyboard.isDown("ShiftRight")) buttons |= BTN_BRACE;
    if (pendingRam) buttons |= BTN_RAM;

    pendingPortShot = pendingStbdShot = pendingSmartShot = pendingRam = false;
    sampleOut.rudder = rudder;
    sampleOut.sailCmd = sailCmd;
    sampleOut.aimYaw = aimYaw;
    sampleOut.buttons = buttons;
    sampleOut.activeAimSide = activeAimSide;
    return sampleOut;
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    clearPendingEdges();
    win?.removeEventListener("blur", handleFocusLoss);
    doc?.removeEventListener("visibilitychange", handleVisibilityChange);
    element.removeEventListener("contextmenu", handleContextMenu);
    keyboard.dispose();
    pointer.dispose();
  };

  return {
    sampleForTick,
    resetEdges,
    getTouchFeedback: () => touchOut,
    isTouchDevice: () => pointer.hasTouchObserved(),
    dispose,
  };
}
