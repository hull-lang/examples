# Hull Examples

Live WebGPU + Wasm 2.0/SIMD128 showcases built with **[Hull](https://hull-lang.org)**, **`@hull-lang/sdk`** and **`@hull-lang/engine`**.

- **Play Live (GitHub Pages):** **[hull-lang.github.io/examples](https://hull-lang.github.io/examples/)**
- **Core Toolchain:** [`hull-lang/hull`](https://github.com/hull-lang/hull) · **Opt-in Game Engine:** [`hull-lang/hull-engine`](https://github.com/hull-lang/hull-engine)

| Showcase | Stack | Highlights | Live |
| :--- | :--- | :--- | :--- |
| **[Helm & Hull](helm-and-hull/)** | Hull + `@hull-lang/engine` | 3D stormy-seas naval combat (`1v1` & `4v4`), 4-point wave buoyancy, GPU frustum culling, GPU compute VFX, Wasm SIMD128 micro-NN captain, **0 `.wgsl` files** | **[Play Live](https://hull-lang.github.io/examples/helm-and-hull/)** |
| **[Cosmos](cosmos/)** | Hull + `@hull-lang/sdk` + Solid 2 | 37 orders of magnitude (`10⁻¹¹ m` to `93 Gly`), **131,072** interactive GPU particles, `@compute(64)`, 3-level HDR bloom, **~48 KB gzip** total | **[Launch Live](https://hull-lang.github.io/examples/cosmos/)** |
| **[Universe](universe/)** | Hull 0.12.1 + `@hull-lang/sdk` + Solid 2 | **2⁹⁶** (79 octillion) deterministic star systems in **221 KB gzip** (**53 KB** Wasm, **56 KB** WGSL, **0** external assets), **517 KB** fixed SoA slab, **131,072** GPU particles, 256-pt FFT oceans, **1.2–4.5 ms** Retina GPU p95 (**120 Hz**) | **[Fly Live](https://hull-lang.github.io/examples/universe/)** |
| **[Reverse Bridge Builder](reverse-bridge/)** | Hull 0.14.0 + `@hull-lang/engine` | Design a gorge a neural bridge engineer can't cross: **1,920** parallel WebGPU physics trials per batch (**~18,600 bridges/s**), Wasm-certified cost golf, 4 vehicle loads, live pin/pier editing, **0 `.wgsl` files** | **[Play Live](https://hull-lang.github.io/examples/reverse-bridge/)** |

---

## 1. Helm & Hull (`helm-and-hull/`)

> **3D stormy-seas naval combat built externally on [`@hull-lang/engine`](https://github.com/hull-lang/hull-engine) — zero hand-written `.wgsl` files, zero UI framework dependencies, and a real Wasm SIMD128 neural-network captain.**

<p align="center">
  <a href="https://hull-lang.github.io/examples/helm-and-hull/">
    <img src="assets/helm-and-hull-hero.jpg" alt="Helm and Hull 3D stormy naval combat" width="100%" />
  </a>
</p>

<p align="center">
  <img src="assets/helm-and-hull-demo.gif" alt="Helm and Hull live broadside action" width="78%" />
</p>

### How It Was Built

Helm & Hull demonstrates the full **Hull + `@hull-lang/engine`** workflow — keeping deterministic simulation, 3D shaders, and bot inference inside typed `.hull` modules while TypeScript handles only WebGPU command encoding and browser I/O:

1. **Deterministic SoA Simulation (`sim.hull` + `sim/*.hull` -> `53.6 KB` Wasm, `0 B/frame` GC):**
   - Extends `@hull-lang/engine/core/slab.hull` and `core/physics.hull` with sailing kinematics, 4-point Gerstner wave buoyancy (`parts/water/buoyancy.hull`), swept ballistic cannonballs, 6-zone hull section damage (bow, port/starboard planks, masts), sea-stack collisions, and finite-state ship/match transitions.
   - Enforces a hard static memory budget (`@budget(hull_kb: 1024, tables: 40)` — `542 KB` slab with `48.3%` headroom) and verifies bit-exact 16-tick rollback + zero reset leaks via `hull run --rollback-check --reset-leak-check`.
2. **100% Pure `.hull -> WGSL` Rendering (`render/{helm_ocean,ships,vfx}.hull` -> `0` `.wgsl` files):**
   - **Sky & Ocean:** Composes `@hull-lang/engine`'s `parts/atmosphere/sky.ts` (`storm` preset) with `render/helm_ocean.hull`, which calls the exact same `@shared fn` Gerstner wave math used by CPU buoyancy and overlays dynamic ship wakes, transom lantern spill, and broadside aiming arcs.
   - **GPU-Driven Instancing & VFX:** Uses `core/render/cull.hull` (3-pass GPU frustum culling + indirect draw compaction), `core/mesh/megabuf.ts` (vertex-pulling baked brigantine, sea-stack, and splinter meshes), and `parts/particles/pool.hull` (GPU compute cannon smoke, water plumes, sparks, and burning embers).
3. **Arc-Disciplined Wasm SIMD128 Micro-NN Captain (`ai/goal_captain.bin` — `18.2 KB`):**
   - Runs a `64 -> 64 -> 6` MLP inside `@hull-lang/engine/parts/nn/mlp_infer.hull` compiled to `1.48 KB` Wasm with **20 native `0xFD` SIMD128 opcodes** (zero JS forward pass).
   - Trained headlessly in **~2 minutes** across **92,160 episodes** (240 generations of OpenAI ES across 10 workers) against Scripted, AggroBroadside, KiteSniper, Rammer, Idle, and Self-Play opponents with explicit port/starboard fire-solution cues (`sim/observations.hull`) and blind-volley penalties.
   - **Verified held-out & behavioral results:** `94%` win rate in 100-game 1v1 held-out (`W 92% / E 96%`), `86%` win rate in 4v4 fleet battles (`+200.3` mean damage delta), and `96.8–100%` firing discipline (holds fire on approach, swings port and starboard broadsides cleanly onto targets).
4. **Automated Verification Harness (`harness/` + `tests/`):**
   - Includes a 5/5 planted-fault oracle suite (stale `Handle(T)` generation traps, dropped cannon hits, projectile tunneling, spawn softlocks, rollback desyncs), side-swap balance gates, and causal counterfactual experiments.

**Controls:** `W / S` sails · `A / D` rudder · `Space` fire aimed broadside (`Q` port / `E` starboard) · `Shift` brace · Mouse/touch aims broadside arc · Top-right `1v1 | 4v4` toggle.

```sh
cd helm-and-hull
bun install
bun run dev        # Live WebGPU dev server
bun run test:all   # Wasm builds, budget proofs, tsc -b, unit tests, 5/5 planted faults, balance & held-out NN gates
```

---

## 2. Cosmos (`cosmos/`)

> **One canvas, 37 orders of magnitude (`10⁻¹¹ m` to `93 Gly`) — built directly on Hull (`@compute(64)`, `gpu hull`, `@shared fn`) + `@hull-lang/sdk` + Solid 2 in ~48 KB gzipped.**

<p align="center">
  <a href="https://hull-lang.github.io/examples/cosmos/">
    <img src="assets/cosmos-strip.jpg" alt="Cosmos: carbon nucleus, Earth, Saturn rings, Milky Way" width="100%" />
  </a>
</p>

<p align="center">
  <img src="assets/cosmos-demo.gif" alt="Cosmos 37 orders of magnitude animated preview" width="78%" />
</p>

### How It Was Built

Cosmos shows what you get when using **Hull directly** (without `@hull-lang/engine`) for high-density procedural WebGPU + Wasm experiences:

1. **Single-Source CPU + GPU Kernel (`src/cosmos.hull` -> `3.6 KB` gzip Wasm + verified `compute.wgsl`):**
   - Stores **131,072 live particles** in `gpu hull Particles[131072]` (`0 B` of Wasm RAM — allocated straight in VRAM) alongside CPU camera tracks, nucleon springs, and Kepler orbital mechanics.
   - One `@compute(64)` kernel in `.hull` drives every particle across all 8 cosmic scales plus real-time 3D magnetic pointer wakes and expanding click shockwaves through Saturn's 41,000-particle rings, the Milky Way, and the final Hull emblem.
   - Shares deterministic `@shared fn` math identically across CPU Wasm and GPU WGSL with zero manual byte-offset math (`GPU_TABLES` + `ENTRY_BINDINGS` reflection via `@hull-lang/vite`).
2. **Zero-Leak WebGPU Render Graph (`src/engine.ts` + `src/render.wgsl` + `src/post.wgsl`):**
   - Built on `@hull-lang/sdk` (`createGpuGraph`, `createMsaaTarget`, `createMipPyramid`, `createShaderBindGroup`, `dispatchChainedCompute`) — completely DOM-free so headless Dawn/Metal QA renders the exact same pipeline as the browser.
   - Procedural 3D geometry (`vertex_index` spheres, diamond lattice bonds, procedural planetary maps, Saturn's ring shadow, volumetric spiral galaxy sheets), additive motion-streaked particles, 3-level HDR bloom, and ACES tone mapping.
   - Offline verified by `hull check --wgsl` and gated at **120 Hz Retina** (`2.6–4.2 ms` p95 at `3456×2234`, `0` GPU texture/buffer leaks, **~48 KB gzip** total site with zero external images or fonts at runtime).

**Controls:** Scroll / pinch / drag bottom ruler to zoom · `Space` play/pause auto-tour · `R` restart at carbon nucleus · Move pointer for 3D magnetic wake · Click/tap for 3D shockwave · Drag to orbit camera.

```sh
cd cosmos
bun install
bun run dev        # Live WebGPU dev server
bun run build      # hull-vite types + tsc --noEmit + minified production bundle
```

---

## 3. Universe (`universe/`)

> **A complete `2⁹⁶`-star-system WebGPU sandbox in ~221 KB gzip with zero external assets — ready to explore live or fork into your own space game.**

<p align="center">
  <a href="https://hull-lang.github.io/examples/universe/">
    <img src="assets/universe-strip.jpg" alt="Four views of a ringed archipelago, a pulsar with twin jets, a violet sunset over a bay, and lava rivers beneath planetary rings" width="100%" />
  </a>
</p>

<p align="center">
  <img src="assets/universe-demo.gif" alt="Flight from a fjord and volcanic peaks to planetary rings and hyperdrive" width="78%" />
</p>

### How It Was Built

1. **Physically grounded 2⁹⁶ universe.** Three signed 32-bit coordinates seed stars, binary companions, 3–6 planets, and moons using stellar insolation, Jeans atmospheric escape, Clausius–Clapeyron liquid windows, Roche/Hill rings, and Keplerian orbits. Share compact `?w=` links to revisit [Ice ridges](https://hull-lang.github.io/examples/universe/?w=a5881NE), [Lava fields](https://hull-lang.github.io/examples/universe/?w=aJ881OI), [Pulsar](https://hull-lang.github.io/examples/universe/?w=co481H8), or [O-class photosphere](https://hull-lang.github.io/examples/universe/?w=Mns-QhjMJCXMr8DfP20).
2. **One terrain, atmosphere & ocean core.** Wasm evaluates [`planet_height`](universe/src/sim/terrain.hull) for collision and scenic arrivals; Hull emits the exact same `@shared` function into WGSL for Morton-sorted quadtree terrain and orbital continents. Water runs a 256-point radix-4 Stockham FFT driven by local gravity with underwater caustics and refraction; skies and clouds run Hillaire multi-scattering LUTs with quarter-res temporal clouds and AgX tone mapping.
3. **Packed Hull micro-NNs & stateless GPU motion.** Three packed Hull MLPs run automatically on every visit: continuous planet morphology/chemistry/audio ([`planet_nn.hull`](universe/src/sim/planet_nn.hull)), scenic landing selection ([`vista_nn.hull`](universe/src/sim/vista_nn.hull)), and initial canyon-glide flight before manual takeover ([`pilot_nn.hull`](universe/src/sim/pilot_nn.hull)). Closed-form curl airflow and a tuned `gpu hull` kernel reconstruct **131,072** weather, spray, ring, and warp particles statelessly every frame.
4. **One render graph & 360° galaxy map.** The browser and headless Dawn run the same [engine](universe/src/engine.ts) across desktop (`~221 KB` gzip total, `1.2–4.5 ms` Retina GPU p95) and mobile (`288 MiB` budget) tiers. Press **M** for the 360° true-color galaxy chart, click any star or planet to warp directly, and press **C** to scan local planets.

Drag or click to steer 360°, **W A D** to fly/strafe, **S** to brake to hover, **Space / Ctrl** to move up/down, **Shift** to boost across space, **Click / Tab** to lock a body, **C** to scan, **M** for the galaxy map, **P** to take a HUD-free photo, and **H** for photo mode. [Controls, architecture, and copy-paste agent prompts to turn this shell into a game →](universe/).

```sh
cd universe
bun install --frozen-lockfile
bun run dev
bun run test       # Wasm flight, controls, astrophysics and replay
bun run build      # Typecheck, Vite production build and bundle/shader checks
bun run qa:pass    # Locked Dawn captures, 5 movies, shader parity and leak checks
```

---

## 4. Reverse Bridge Builder (`reverse-bridge/`)

> **Design a gorge that a neural bridge engineer can't cross — up to 1,920 parallel WebGPU physics trials per batch with deterministic Wasm certification and zero hand-written `.wgsl` files.**

<p align="center">
  <a href="https://hull-lang.github.io/examples/reverse-bridge/">
    <img src="assets/reverse-bridge-strip.jpg" alt="Timber truss, structural collapse, cable-stay bridge, and multi-span viaduct in Reverse Bridge Builder" width="100%" />
  </a>
</p>

<p align="center">
  <img src="assets/reverse-bridge-demo.gif" alt="Live neural bridge evolution and crossing playback in Reverse Bridge Builder" width="78%" />
</p>

### How It Was Built

1. **Worker WebGPU Swarm + Wasm Certification (`src/sim/swarm.hull` + `src/sim/step.hull` -> `23.4 KB` gzip Wasm, `256 KB` SoA slab):**
   - A dedicated Web Worker simulates **1,920** candidate bridges in parallel at 720 Hz across four `@tune`-annotated compute kernels (`assemble`, `pull_links`, `move_joints`, `test_bridges`) — reaching **~18,600 bridges/s** in headless Dawn with **11,520/11,520** GPU/Wasm verdict parity.
   - A 476-weight neural network (`src/sim/network.hull`) seeds trusses, cable stays, and arches, then `mutations.hull` whittles pieces, moves joints, swaps stock, and sizes individual cross-sections. Every nominee is re-certified in deterministic Wasm before it can take the stage.
2. **100% Pure `.hull -> WGSL` Rendering (`src/render/scene.hull` -> `0` `.wgsl` files):**
   - Renders twin trusses with live axial/bending stress colors, fracture sparks and splinters, articulated wheels across 4 vehicles (1.8 t Scout to 16 t Titan), alpine rapids, wakes, and editing guides over `@hull-lang/engine` (`1.19 ms` p95 at 1× / `5.98 ms` p95 at 16× on `3456×2234` Retina, `0` GPU leaks).
3. **Live Architect Toolkit:**
   - Edit span width (`16–72 m`), cliff elevation (`−5` to `+5 m`), vehicle load, stock toggles (Timber / Steel / Cables), budget caps (`$8k–$200k`), Strict vs. Any% rules, cliff pins (**P**), and river piers (**B**) mid-crossing. [Full controls, $11k timber challenge, and verification guide →](reverse-bridge/).

```sh
cd reverse-bridge
bun install --frozen-lockfile
bun run dev        # Live WebGPU dev server
bun run check      # Line limits, hull fmt, @budget proof, WGSL verifier
bun run verify:det # Bit-exact 16-tick rollback + zero reset leak check
bun run test:sim   # Wasm SIMD physics, mutations, and $11k/$18k challenges
bun run build      # Hull types, tsc --noEmit, Vite production bundle
```

---

## License

MIT — see [LICENSE](LICENSE).
