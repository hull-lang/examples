import type { HullTables } from "../sim/step.hull?wasm";
import { stressColor } from "../render/bridge";
import type { Editor } from "../render/supports";

export function element<T extends Element = HTMLElement>(id: string) {
  const node = document.querySelector<T>("#" + id);
  if (!node) throw Error("Missing HUD element " + id);
  return node;
}

const whole = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const exact = (value: number) => "$" + whole.format(Math.ceil(value));
const money = (n: number) => "$" + Math.ceil(n / 100) / 10 + "k";
const percent = (n: number) => (n < 1 ? Math.floor(n * 100) : 100) + "%";

export function createTelemetry(tables: HullTables, width: number) {
  const { Lab, Trial, Brain } = tables;
  element("batch-size").textContent = "GPU · " + width;
  const total = element("tested"), speed = element("throughput"), verdict = element("verdict");
  const chart = element("weights");
  const weights = Array.from({ length: Brain.elite.length }, (_, i) => {
    const cell = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    cell.setAttribute("width", "4");
    cell.setAttribute("height", "4");
    cell.setAttribute("rx", "1");
    cell.setAttribute("x", String(i % 28 * 6));
    cell.setAttribute("y", String(Math.floor(i / 28) * 6));
    chart.append(cell);
    return cell;
  });
  const population = element("population");
  const bars = Array.from({ length: Trial.len }, () => {
    const bar = document.createElement("i");
    population.append(bar);
    return bar;
  });
  const gen = element("generation"), state = element("state"), crossing = element("crossing");
  const best = element("best"), rail = element("progress"), beams = element("beams");
  const stress = element("stress"), needle = element("needle"), hint = element("hint");
  const solved = element("success"), result = element("result"), score = element("score");
  const cutChip = element("cut");
  const area = element("area"), curve = element("curve"), tip = element("tip");
  const meter = element("balance"), spent = element("spent"), cost = element("cost");
  const palette = cost.closest("section");
  let version = -1, lastSample = -1, record = 0, lastCost = -1, lastCap = -1;
  let lastRate = -1, lastTotal = -1, lastVisible = -1;
  const lastWeights = new Float32Array(weights.length).fill(NaN);
  const history: number[] = [];
  const show = (node: Element, value: string) => {
    if (node.textContent !== value) node.textContent = value;
  };

  function clear() {
    history.length = 0;
    cutChip.hidden = true;
    version = -1;
    lastSample = -1;
  }

  function draw(paused: boolean, editor: Editor, trialsPerSecond: number) {
    const tested = Lab.tested[0] ?? 0;
    if (lastTotal !== tested) {
      show(total, whole.format(tested));
      lastTotal = tested;
    }
    if (lastRate !== trialsPerSecond) {
      show(speed, whole.format(trialsPerSecond));
      lastRate = trialsPerSecond;
    }
    const editing = editor.mode !== "view";
    const visible = Trial.cost[0] ?? 0;
    const price = tested ? Brain.price[0] ?? visible : visible;
    const cap = Lab.budget[0] ?? 0;
    const over = cap > 0 && price > cap;
    if (price !== lastCost || cap !== lastCap || visible !== lastVisible) {
      const max = cap || 200000;
      lastCost = price;
      lastVisible = visible;
      lastCap = cap;
      palette?.classList.toggle("over", over);
      meter.setAttribute("aria-valuemax", String(max));
      meter.setAttribute("aria-valuenow", String(Math.min(max, price)));
      const text = exact(price) + (cap ? " of " + money(cap) : " · Unlimited");
      meter.setAttribute("aria-valuetext", text);
      cost.title = text + (price === visible ? "" : " best · " + exact(visible) + " on stage");
      show(cost, (price < 18000 ? exact(price) : money(price)) + (cap ? " / " + money(cap) : ""));
      spent.style.transform = "scaleX(" + Math.min(1, price / max) + ")";
    }
    const generation = Lab.generation[0] ?? 0, stage = Lab.stage[0];
    const drive = Trial.drive[0];
    const held = Lab.failures[0] ?? 0;
    record = Math.max(held, record);
    const progress = Trial.progress[0] ?? 0;
    const maxStress = Trial.stress[0] ?? 0;
    const any = Lab.rules[0] === 1;
    const won = Boolean(Lab.crossings[0]) || stage === 2;
    const liveBest = Math.max(Lab.best[0] ?? 0, stage === 0 ? progress : 0);
    for (const [index, bar] of bars.entries()) {
      if (index && lastSample === Lab.samples[0]) continue;
      const m = 4 * Math.floor(Math.max(0, index - 1) * width / (bars.length - 1));
      const code = index ? (tested ? (Brain.scores[m + 3] ?? 0) & 7 : 0) : drive;
      const crossed = index === 0 ? progress : tested ? Brain.scores[m] ?? 0 : 0;
      const height = Math.round(15 + 85 * crossed) + "%";
      const barState = code === 4 ? "crossed" : code === 5 ? "over"
        : code === 2 || code === 3 ? "failed" : index ? "waiting" : "testing";
      if (bar.dataset.state !== barState) bar.dataset.state = barState;
      if (bar.style.height !== height) bar.style.height = height;
    }
    const status = paused ? "Paused" : stage === 2 ? "Crossed" : stage === 1 ? "Retesting"
      : drive === 1 ? any ? "Airborne" : "Falling" : drive === 2 ? "Splash" : drive === 3 ? "Failed"
      : drive === 5 ? "Over cap" : won ? "Replaying" : Lab.best[0] === 1 ? "Verifying" : "Testing";
    if (state.textContent !== status) {
      show(state, status);
      state.parentElement?.setAttribute("data-state", paused ? "paused"
        : (drive === 1 && !any) || drive === 2 || drive === 3 || drive === 5 ? "danger" : "live");
    }
    show(gen, String(generation).padStart(2, "0"));
    show(crossing, percent(progress));
    show(best, percent(liveBest));
    rail.style.transform = "scaleX(" + progress + ")";
    show(beams, String(Trial.members[0]));
    show(stress, Math.round(maxStress * 100) + "%");
    stress.style.color = "#" + stressColor(maxStress).toString(16).padStart(6, "0");
    needle.style.left = Math.min(99, maxStress * 100) + "%";
    const hideResult = !won || editing;
    if (solved.hidden !== hideResult) solved.hidden = hideResult;
    const stalled = tested > 0 && (Brain.stalled[0] ?? 0) >= 12;
    const passed = Lab.shown_verdict[0] === 4 || Lab.shown_verdict[0] === 5;
    hint.hidden = !editing && !editor.dragging && !stalled && (won || drive === 1 || drive === 2);
    hint.classList.toggle("editing", editing);
    hint.classList.toggle("stalled", !editing && stalled);
    const target = editor.hover;
    const toolText = target?.kind === "pin"
      ? "Pin   ·   Inset " + target.inset.toFixed(2) + " m   ·   Height " + (-target.depth).toFixed(2) + " m"
      : target?.kind === "pillar" ? "Pillar   ·   X " + target.x.toFixed(2) + " m   ·   Y " + target.y.toFixed(2) + " m"
      : editor.mode === "pins" ? "Tap a rail to add a pin. Drag to move. Tap again to remove."
      : "Tap below the road. Drag the cap to move it. Tap again to remove.";
    const dropped = Lab.dropped[0] ?? 0, saved = Lab.saved[0] ?? 0;
    const cut = dropped > 0 ? dropped + (dropped === 1 ? " piece cut" : " pieces cut") + " · " : "";
    const delta = passed && saved >= 1 ? cut + exact(saved) + " saved" : "";
    show(hint, editing || editor.dragging ? toolText
      : !Lab.materials[0] ? "Deck only. Enable a material to allow braces and ties."
      : cap && cap < (Lab.deck_floor[0] ?? 0) ? "The deck alone costs at least $" + Math.floor(Lab.deck_floor[0] ?? 0).toLocaleString("en-US") + "."
      : stalled ? ((Lab.materials[0] ?? 0) & 6) === 0
        ? "Timber is struggling. Try Steel, Cables or a pillar."
        : "No crossing yet. Add a support, shorten the span or lighten the load."
      : over ? (delta ? delta + " · " : "") + exact(price - cap) + " over budget"
      : delta ? delta + " on this design"
      : held ? "Generations held     " + held + "   ·   Session best     " + record
      : "Change the gorge or drag a support. Can you stop the crossing?");
    show(verdict, any ? "Far bank reached" : "Bridge holds");
    const count = (Trial.members[0] ?? 0) + (Trial.broken[0] ?? 0);
    show(result, exact(visible) + " · " + count + " pieces" + (Lab.golf[0] && delta ? " · " + delta : ""));

    const active = Lab.edition[0] ?? 0;
    if (active !== version) {
      version = active;
      cutChip.hidden = true;
      if (active && delta && dropped > 0) {
        cutChip.hidden = false;
        show(cutChip, "−" + dropped);
        cutChip.title = cut + exact(saved) + " saved";
        cutChip.animate?.([{ opacity: 1 }, { opacity: 1, offset: 0.72 }, { opacity: 0 }],
          { duration: 1400, fill: "forwards" });
      }
      for (const [index, cell] of weights.entries()) {
        const w = (active ? Brain.elite : Brain.genes)[index] ?? 0;
        if (w === lastWeights[index]) continue;
        lastWeights[index] = w;
        cell.setAttribute("fill", w > 0 ? "#62e1c4" : "#ffad4a");
        cell.setAttribute("opacity", String(Math.min(1, 0.095 + Math.abs(w) * 2.73)));
      }
    }
    // Plot one verified result per batch, independent of the replay clock.
    const sample = Lab.samples[0] ?? 0;
    if (sample !== lastSample) {
      lastSample = sample;
      const scoreNow = Lab.fitness[0] ?? 0;
      history.push(scoreNow);
      if (history.length > 96) history.shift();
      show(score, scoreNow.toFixed(1));
      const low = Math.min(0, ...history);
      let path = "", x = 0, y = 0;
      for (let i = 0; i < history.length; i++) {
        x = 2 + i * 118 / Math.max(8, history.length - 1);
        y = 39 - Math.min(1, Math.max(0, ((history[i] ?? 0) - low) / (129 - low))) * 36;
        path += (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1);
      }
      curve.setAttribute("d", path);
      area.setAttribute("d", path + "V42H2Z");
      tip.setAttribute("cx", String(x));
      tip.setAttribute("cy", String(y));
    }
  }
  return { draw, clear, dispose() { chart.replaceChildren(); population.replaceChildren(); } };
}
