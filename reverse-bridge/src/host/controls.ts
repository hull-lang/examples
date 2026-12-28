import { KeyboardState } from "@hull-lang/engine/core/host/input_devices";
import type { HullProgram } from "../sim/step.hull?wasm";
import type { GameRenderer } from "../render/renderer";
import type { Editor, Support } from "../render/supports";
import { speeds } from "./clock";
import { installed } from "./picking";
import { bindPointer } from "./pointer";
import type { Sound } from "./sound";
import { createTelemetry, element } from "./telemetry";
import { applySupports, presetIndex, terrains } from "./terrains";

const vehicles = [["scout", 1.8], ["heavy", 4], ["dumper", 8.5], ["titan", 16]] as const;
const stock = [["timber", 1], ["steel", 2], ["cables", 4]] as const;

export function bindControls(
  canvas: HTMLCanvasElement, program: HullProgram, renderer: GameRenderer, sound: Sound, resetClock: () => void, width: number,
) {
  const { actions, tables } = program;
  const { camera, editor, effects } = renderer;
  const { Lab, VfxSpawns } = tables;
  const events = new AbortController();
  const { signal } = events;
  const telemetry = createTelemetry(tables, width);
  const terrain = element<HTMLSelectElement>("preset");
  const gap = element<HTMLInputElement>("gap"), rise = element<HTMLInputElement>("rise");
  const budget = element<HTMLInputElement>("budget");
  const pause = element("pause");
  const guide = element<HTMLDialogElement>("guide"), hud = element("hud");
  const settings = element("settings"), materials = element("materials");
  let paused = false, rate: number = 1;
  let lastPreset: typeof terrains[number] = terrains[0];

  function setRate(speed: number) {
    rate = speed;
    for (const s of speeds) element("speed-" + s).setAttribute("aria-pressed", String(speed === s));
  }

  function syncControls() {
    const width = Lab.gap[0] ?? 0, height = Lab.rise[0] ?? 0;
    gap.value = String(width);
    rise.value = String(height);
    const limit = Lab.budget[0] ?? 0;
    if (limit) budget.value = String(limit / 1000);
    for (const slider of [gap, rise, budget]) {
      const fraction = (slider.valueAsNumber - Number(slider.min)) / (Number(slider.max) - Number(slider.min));
      slider.style.setProperty("--fill", fraction * 100 + "%");
    }
    element("gap-value").textContent = width + " m";
    element("rise-value").textContent = (height > 0 ? "+" : "") + height + " m";
    for (const [id, mass] of vehicles) {
      element(id).setAttribute("aria-pressed", String(Lab.mass[0] === Math.fround(mass)));
    }
    for (const [id, bit] of stock) {
      element(id).setAttribute("aria-pressed", String(Boolean((Lab.materials[0] ?? 0) & bit)));
    }
    element("strict").setAttribute("aria-checked", String(Lab.rules[0] === 0));
    element("golf").setAttribute("aria-checked", String(Lab.golf[0] === 1));
    element("cap").setAttribute("aria-checked", String(Boolean(limit)));
    element("budget-value").textContent = limit ? "$" + limit / 1000 + "k" : "Unlimited";
    element<HTMLButtonElement>("less").disabled = !limit || budget.valueAsNumber <= Number(budget.min);
    element<HTMLButtonElement>("more").disabled = !limit || budget.valueAsNumber >= Number(budget.max);
    budget.setAttribute("aria-valuetext", limit ? "$" + limit.toLocaleString("en-US") : "Unlimited");
    const pins = Lab.depth.filter(Boolean).length, pillars = Lab.pier_depth.filter(Boolean).length;
    element("pin-count").textContent = pins + "/8";
    element("pillar-count").textContent = pillars + "/3";
    element<HTMLButtonElement>("clear").disabled = pins + pillars === 0;
    const currentPreset = presetIndex(Lab);
    terrain.selectedIndex = currentPreset;
    element("preset-title").textContent = terrain.options[currentPreset]?.text ?? "Custom gorge";
    element("next").textContent = lastPreset === terrains.at(-1) ? "New trial" : "Next gorge";
  }

  function edit(action: () => void) {
    const start = VfxSpawns.len;
    action();
    if (VfxSpawns.len > start) {
      effects.emit(VfxSpawns, start, rate);
      sound.hit(VfxSpawns, start, rate);
    }
    telemetry.clear();
    syncControls();
  }

  function changeSupport(target: Support, remove: boolean) {
    edit(() => {
      if (target.kind === "pin") actions.set_pin(target.slot, target.inset, remove ? 0 : target.depth);
      else if (remove) actions.remove_pillar(target.slot);
      else actions.set_pillar(target.slot, target.x, target.y);
    });
  }
  const resetPointer = bindPointer(canvas, camera, editor, Lab, changeSupport, signal);

  function layout() {
    if (window.innerHeight <= 630 || (window.innerWidth <= 760 && window.innerHeight < 760)) return "folded";
    return window.innerWidth <= 760 ? "stacked" : "wide";
  }
  let size = layout();
  function fold(panel: HTMLElement, hide: boolean) {
    panel.hidden = hide;
    const button = panel === settings ? "fold" : "fold-materials";
    element(button).setAttribute("aria-expanded", String(!hide));
    if (!hide && size !== "wide") {
      fold(panel === settings ? materials : settings, true);
    }
  }
  function tool(mode: Editor["mode"]) {
    if ((editor.mode === "view") !== (mode === "view")) camera.home(mode !== "view");
    editor.mode = mode;
    hud.dataset.tool = mode;
    if (mode !== "view") {
      hud.hidden = false;
      fold(settings, false);
    }
    element("pins").setAttribute("aria-pressed", String(mode === "pins"));
    element("pillars").setAttribute("aria-pressed", String(mode === "pillars"));
    element("pin-label").textContent = mode === "pins" ? "Done" : "Pins";
    element("pillar-label").textContent = mode === "pillars" ? "Done" : "Pillars";
    resetPointer();
  }
  function toggleTool(mode: "pins" | "pillars") {
    tool(editor.mode === mode ? "view" : mode);
  }
  function setPause(next: boolean) {
    paused = next;
    const text = paused ? "Resume" : "Pause";
    pause.title = text + " (Space)";
    pause.setAttribute("aria-label", text);
    element("play-icon").setAttribute("d", paused ? "M7 4v16l13-8z" : "M6 5h4v14H6zM14 5h4v14h-4z");
    resetClock();
  }
  function setTerrain(index: number) {
    const preset = terrains[index];
    if (!preset) throw Error("Invalid terrain selection");
    lastPreset = preset;
    tool("view");
    edit(() => {
      actions.set_canyon(preset.gap, preset.rise, preset.tons);
      applySupports(program, preset);
    });
    camera.home();
  }
  function adjust(tons = Lab.mass[0] ?? 1.8) {
    const width = gap.valueAsNumber, height = rise.valueAsNumber;
    if (width === Lab.gap[0] && height === Lab.rise[0] && Math.fround(tons) === Lab.mass[0]) return;
    edit(() => actions.set_canyon(width, height, tons));
  }
  function reset() {
    actions.reset_game(42, 1 / 60);
    effects.clear();
    telemetry.clear();
    lastPreset = terrains[0];
    budget.value = budget.defaultValue;
    tool("view");
    camera.home();
    setRate(1);
    setPause(false);
    syncControls();
  }
  function restart(mode: "mutate" | "retrain" | "replay") {
    effects.clear();
    if (mode === "retrain") {
      telemetry.clear();
      actions.retrain();
    } else if (mode === "replay") actions.replay();
    else {
      telemetry.clear();
      actions.mutate();
    }
    tool("view");
    setPause(false);
  }
  function onClick(id: string, callback: () => void) {
    element(id).addEventListener("click", (e) => {
      callback();
      if (e.detail > 0 && !guide.open) canvas.focus({ preventScroll: true });
    }, { signal });
  }

  onClick("pause", () => setPause(!paused));
  onClick("mutate", () => restart("mutate"));
  onClick("retrain", () => restart("retrain"));
  onClick("replay", () => restart("replay"));
  onClick("reset", reset);
  onClick("fold", () => fold(settings, !settings.hidden));
  onClick("fold-materials", () => fold(materials, !materials.hidden));
  onClick("home", () => camera.home(editor.mode !== "view"));
  for (const [id, tons] of vehicles) onClick(id, () => adjust(tons));
  onClick("pins", () => toggleTool("pins"));
  onClick("pillars", () => toggleTool("pillars"));
  onClick("clear", () => { resetPointer(); edit(() => actions.clear_supports()); });
  onClick("restore", () => { resetPointer(); edit(() => applySupports(program, lastPreset)); });
  onClick("help", () => guide.showModal());
  onClick("strict", () => edit(() => actions.set_rules(Lab.rules[0] === 0 ? 1 : 0)));
  onClick("golf", () => {
    actions.set_golf(Lab.golf[0] ? 0 : 1);
    syncControls();
  });
  onClick("cap", () => edit(() => actions.set_budget(Lab.budget[0] ? 0 : budget.valueAsNumber * 1000)));
  for (const [id, direction] of [["less", -1], ["more", 1]] as const) {
    onClick(id, () => edit(() => actions.set_budget((budget.valueAsNumber + direction) * 1000)));
  }
  for (const [id, bit] of stock) {
    onClick(id, () => edit(() => actions.set_materials((Lab.materials[0] ?? 0) ^ bit)));
  }
  for (const s of speeds) onClick("speed-" + s, () => setRate(s));
  onClick("sound", () => {
    const active = sound.toggle();
    element("sound").setAttribute("aria-pressed", String(active));
    element("sound-icon").setAttribute("d", active ? "M16 8q4 4 0 8m3-11q7 7 0 14" : "m16 9 6 6m-6 0 6-6");
  });
  onClick("next", () => {
    const next = terrains.indexOf(lastPreset) + 1;
    if (next === terrains.length) restart("retrain");
    else {
      setTerrain(next);
      setPause(false);
    }
  });
  gap.addEventListener("input", () => adjust(), { signal });
  rise.addEventListener("input", () => adjust(), { signal });
  budget.addEventListener("input", () => edit(() => actions.set_budget(budget.valueAsNumber * 1000)), { signal });
  terrain.addEventListener("change", () => setTerrain(terrain.selectedIndex), { signal });
  guide.addEventListener("close", resetClock, { signal });

  const keyboard = new KeyboardState({
    onKeyDown(e) {
      if (guide.open || e.repeat || document.activeElement?.closest("input,select,dialog")) return;
      const number = /^(?:Digit|Numpad)([1-5])$/.exec(e.code);
      if (number) {
        const speed = speeds[Number(number[1]) - 1];
        if (speed) setRate(speed);
        return;
      }
      if (e.code === "Slash") {
        e.preventDefault();
        guide.showModal();
      }
      if (e.code === "Escape") {
        hud.hidden = false;
        tool("view");
      }
      if (e.code === "Delete" && editor.hover && installed(Lab, editor.hover)) {
        changeSupport(editor.hover, true);
        resetPointer();
      }
      if (e.code === "Space" && !(document.activeElement instanceof HTMLButtonElement)) {
        e.preventDefault();
        setPause(!paused);
      }
      if (e.code === "KeyH") {
        hud.hidden = !hud.hidden;
        if (hud.hidden) {
          tool("view");
          canvas.focus({ preventScroll: true });
        }
      }
      if (e.code === "KeyR") {
        hud.hidden = false;
        reset();
      }
      if (e.code === "KeyM") restart("mutate");
      if (e.code === "KeyT") restart("retrain");
      if (e.code === "KeyC") camera.home(editor.mode !== "view");
      if (e.code === "KeyP") toggleTool("pins");
      if (e.code === "KeyB") toggleTool("pillars");
    },
  });
  function fitPanels() {
    fold(materials, size !== "wide");
    fold(settings, editor.mode === "view" && size === "folded");
  }
  window.addEventListener("resize", () => {
    const next = layout();
    if (next === size) return;
    size = next;
    fitPanels();
  }, { signal });
  fitPanels();
  tool("view");
  syncControls();
  return {
    get rate() { return guide.open || paused ? 0 : rate; },
    draw(trialsPerSecond = 0) { telemetry.draw(paused || guide.open, editor, trialsPerSecond); },
    dispose() {
      events.abort();
      keyboard.dispose();
      telemetry.dispose();
      if (guide.open) guide.close();
    },
  };
}
