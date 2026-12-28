import type { LabTableView } from "../sim/step.hull?wasm";
import type { OrbitCamera } from "../render/camera";
import type { Editor, Support } from "../render/supports";
import { dragSupport, installed, location, pickSupport } from "./picking";

type Point = { x: number; y: number };
type Gesture =
  | { kind: "pan" | "orbit" | "pinch" }
  | { kind: "support"; start: Point; target: Support; offset: Point; exists: boolean; dragged: boolean; remove: boolean };

export function bindPointer(
  canvas: HTMLCanvasElement, camera: OrbitCamera, editor: Editor, lab: LabTableView,
  change: (target: Support, remove: boolean) => void, signal: AbortSignal,
) {
  const active = new Map<number, Point>();
  let gesture: Gesture | null = null;
  const opts = { signal };
  const ndc = (e: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    return { x: (e.clientX - rect.left) * 2 / rect.width - 1, y: 1 - (e.clientY - rect.top) * 2 / rect.height };
  };
  function hover(target: Support | null) {
    editor.hover = target;
    editor.dragging = gesture?.kind === "support" && gesture.dragged;
    canvas.dataset.cursor = editor.dragging ? "drag" : target && installed(lab, target)
      ? "pin" : editor.mode !== "view" ? "edit" : "";
  }
  function reset() {
    gesture = null;
    active.clear();
    hover(null);
  }
  canvas.addEventListener("contextmenu", (e) => e.preventDefault(), opts);
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    camera.zoom(Math.exp(e.deltaY * (e.deltaMode === 0 ? 0.0012 : 0.034)));
    hover(null);
  }, { signal, passive: false });
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button > 2) return;
    e.preventDefault();
    canvas.focus({ preventScroll: true });
    canvas.setPointerCapture(e.pointerId);
    const start = { x: e.clientX, y: e.clientY };
    active.set(e.pointerId, start);
    if (active.size > 1) {
      gesture = { kind: "pinch" };
      hover(null);
      return;
    }
    const radius = e.pointerType === "touch" ? 28 / canvas.clientHeight : 0;
    const point = ndc(e);
    const target = pickSupport(camera, lab, editor.mode, point, radius);
    const remove = e.button === 2;
    if (target && !e.shiftKey && e.button !== 1 && (!remove || installed(lab, target))) {
      const exists = installed(lab, target);
      const anchor = location(lab, target);
      const press = camera.wallPoint(point.x, point.y);
      if (!press) return;
      const offset = { x: anchor.x - press.x, y: anchor.y - press.y };
      gesture = { kind: "support", start, target, exists, dragged: false, remove, offset };
      hover(target);
      return;
    }
    gesture = { kind: e.shiftKey || e.button !== 0 ? "pan" : "orbit" };
    hover(null);
    canvas.dataset.cursor = "drag";
  }, opts);
  canvas.addEventListener("pointermove", (e) => {
    const prev = active.get(e.pointerId);
    if (!prev || !gesture) {
      if (active.size) return;
      hover(pickSupport(camera, lab, editor.mode, ndc(e)));
      return;
    }
    const dx = e.clientX - prev.x, dy = e.clientY - prev.y;
    active.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (gesture.kind === "pinch") {
      for (const [id, other] of active) {
        if (id === e.pointerId) continue;
        const before = Math.hypot(prev.x - other.x, prev.y - other.y);
        const after = Math.hypot(e.clientX - other.x, e.clientY - other.y);
        if (after > 1 && before > 1) camera.zoom(before / after);
        camera.pan(dx / 2, dy / 2, canvas.clientHeight);
        break;
      }
    } else if (gesture.kind === "support") {
      if (gesture.remove) return;
      if (Math.hypot(e.clientX - gesture.start.x, e.clientY - gesture.start.y) > 4) gesture.dragged = true;
      if (!gesture.dragged) return;
      const point = ndc(e);
      const p = camera.wallPoint(point.x, point.y);
      if (!p) return;
      const hit = dragSupport(lab, { x: p.x + gesture.offset.x, y: p.y + gesture.offset.y }, gesture.target);
      if (hit) {
        gesture.target = hit;
        change(hit, false);
        hover(hit);
      }
    } else if (gesture.kind === "pan") camera.pan(dx, dy, canvas.clientHeight);
    else camera.orbit(dx, dy);
  }, opts);
  canvas.addEventListener("pointerup", (e) => {
    if (!active.delete(e.pointerId)) return;
    if (gesture?.kind === "support" && !gesture.dragged) {
      const target = gesture.target;
      const editing = editor.mode === (target.kind === "pin" ? "pins" : "pillars");
      if (!gesture.exists || editing || gesture.remove) change(target, gesture.exists);
    }
    gesture = active.size ? { kind: "orbit" } : null;
    hover(null);
  }, opts);
  canvas.addEventListener("pointercancel", reset, opts);
  canvas.addEventListener("lostpointercapture", (e) => { if (active.has(e.pointerId)) reset(); }, opts);
  canvas.addEventListener("pointerleave", () => { if (!active.size) hover(null); }, opts);
  window.addEventListener("blur", reset, opts);
  return reset;
}
