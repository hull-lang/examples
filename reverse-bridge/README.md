# Reverse Bridge Builder · Architect Toolkit

Design a gorge that a neural bridge engineer can’t cross. Take away steel, widen the gap, or move a bearing under the truck. A Web Worker tests 1,920 bridges at a time on its own WebGPU device. The viewport plays the big changes while the engineer keeps cutting costs.

## Run locally

Use Bun, Hull 0.14.0 (or `@hull-lang/vite` auto-fetch) and a WebGPU browser with Wasm SIMD128. The GLBs in `public/assets/` and both fonts ship locally.

```sh
bun install --frozen-lockfile
bun run dev
```

Open the URL printed by Vite.

### Try the $11k challenge

1. Press **R** for Alpine Gorge. Keep the 26 m gap, +1 m landing and 1.8 t Scout.
2. Leave **Strict** off and **Timber** on. Switch **Steel** and **Cables** off. Drag the budget to **$11k**.
3. Search starts on each edit. Look for an opening where a timber tie replaces a road panel. Turn **Cost Golf** off to hold the first qualifying finish. **Replay** loads the latest certified design, including small changes. Press **T** to try a fresh network.
4. Turn **Strict** on and raise the cap to **$18k**. Watch the engineer start cutting individual pieces from an intact truss.

For a different challenge, select **Multi-Span Viaduct**, turn off the cap and press **B**. Drag the middle bearing down as the Hauler approaches it.

## Controls

| Control | Action |
| --- | --- |
| Terrain menu | Alpine Gorge (26 m), Asymmetric Drop (30 m), Wide Canyon (38 m), No-Pier Span (42 m), Multi-Span Viaduct (60 m) or Mega Canyon (70 m) |
| Gap width / Right cliff | Change the span from 16 to 72 m or the right landing from −5 to +5 m |
| Vehicle load | Scout (1.8 t), Hauler (4.0 t), Dumper (8.5 t) or Titan (16.0 t) |
| Timber / Steel / Cables | Toggle each stock type independently. The Cables switch also controls towers. Removing stock breaks those members on the current bridge. |
| Strict | Off by default. Switch on to require a continuous road, no jumps, no breaks and less than 5% sag. |
| Cost Golf | Keep searching for cheaper solutions after a win. On by default. Turn it off to freeze the winning playback at the finish. |
| Budget cap | Switch the cap on or off. Drag the slider from $8k to $200k and use − or + for $1k steps. Hover over the total for whole dollars. |
| **P** / Pins | Tap the marked rails to install up to four pins per cliff. Drag to set the inset and height above or below the approach. |
| **B** / Pillars | Tap below the road to install up to three piers. Drag the cap or shaft horizontally and vertically to adjust the position and bearing height. |
| Tap / Right-click / **Delete** | Tap a support in its own tool to remove it. Right-click it or hover and press Delete in any mode. |
| Clear / Reset supports | Remove all supports or restore the last preset’s supports on the current terrain |
| **1** / **2** / **3** / **4** / **5** | Replay at 1×, 2×, 4×, 8× or 16×. Search speed is independent of the playback clock. |
| **Space** / **Escape** | Pause or resume playback and search / leave editing and restore the HUD |
| **M** / **T** / **R** | Mutate the current network / start fresh on this site / restore Alpine Gorge, all materials, unlimited budget, 1× and seed 42 |
| Drag / Shift-drag / right-drag | Orbit / pan / pan. Grab an existing support to move it even outside its tool. |
| Scroll / pinch / two-finger drag | Zoom / zoom / pan |
| **C** / **H** / **?** | Recenter the camera / hide or show the HUD / open the guide |
| Speaker | Enable or mute sound |

Editing preserves the existing bridge’s rest lengths. Small changes can hold. Large changes can snap struts, strand the vehicle on a pier or send it into the river. Budget and rules edits let the previous graph compete again under the new constraints. Geometry, load and stock edits restart the search from neural proposals. Changing presets preserves your material choices, rules and budget. Keyboard shortcuts leave focused sliders, menus and the guide alone.

## Vehicle loads

| Vehicle | Mass | Axles | Wheelbase | Tire radius |
| --- | ---: | ---: | ---: | ---: |
| Scout | 1.8 t | 2 | 2.32 m | 0.49 m |
| Hauler | 4.0 t | 2 | 2.60 m | 0.55 m |
| Dumper | 8.5 t | 3 | 3.92 m | 0.56 m |
| Titan | 16.0 t | 2 | 4.54 m | 0.84 m |

The Hauler uses the Scout chassis at 1.12× scale with cargo. The Dumper and Titan have their own Sculta models. The Dumper’s rear tandem spreads the load across two axles 1.28 m apart. The Titan puts its full weight on two axles. The physics uses separate tire contacts, body dimensions and pitch inertia for each vehicle.

Try **No-Pier Span** with the Dumper and only Timber. Add three piers near the quarter points to shorten the unsupported lengths. Switch to the Titan to see how much the axle load matters. Concrete caps support the full width of an overlapping panel, including panels whose joints lie outside the cap. The shaft blocks free joints, tires and the chassis. Landing on concrete gives the truck no traction.

## Reading a trial

- **Strict on** requires an unbroken, continuous road. Deflection must stay below 5% of the span. Losing all tire contacts over the gap disqualifies the design. The driver slows for steep grades and must finish upright on the far approach with every axle down and speed below 0.5 m/s.
- **Strict off** accepts missing road panels, jumps, sag and broken members. A landing must put every axle on the far bank with the truck upright. Catching a panel can restore traction after a flight. A roof strike or a landing on a pier earns no wheel contact.
- **Crossing** follows the trailing axle of the live truck. **Best crossing** includes the verified search results. An over-budget crossing can become the parent of cheaper designs. Only an affordable crossing reaches 100%.
- **Tested** counts completed GPU trials on this challenge. **Bridges/s** is a smoothed rate including proposal generation, GPU work, readback and Wasm certification. The gold bar follows the live truck. The other 15 sample the latest batch. Red marks failure, amber marks overspend and green marks a win.
- **Neural brain** shows the seed network’s 476 weights and biases. Hue encodes sign and opacity encodes magnitude. The fitness curve samples the champion after each round. Editing a graph can improve its fitness without changing the weights.
- **Stress** compares axial force with member capacity. The deck also carries bending loads. Blue steel shifts to emerald under load. Timber starts warm brown. Amber signals strain, red signals yield. A snap releases sparks or splinters. Mint streaks mark pieces cut by the optimizer.
- **Materials** shows the best certified bill. The meter turns red above the cap. Hover over the price to compare it with the bridge on stage. The beam counter tracks surviving members on that bridge. A break never refunds the cost of the original piece.
- **Milestones** keep small edits from interrupting a crossing. Watch for new connections, added or removed pieces, material changes, the first complete crossing and the first win within budget. Other improvements appear when they save 4% or add eight percentage points of progress since the last swap. The counters, price and fitness curve update every round.

### Costs

Prices are game dollars per metre of installed span. The engineer can change the section area `A` of each edge independently. Tower prices cover a pair of uprights. The cost of pier towers includes the distance from the bearing to the road.

| Part | Cost per metre | Behavior |
| --- | ---: | --- |
| Road deck | $220 + $96 × A | Pinned splices limit tension to the lesser of 44 × A and 110 kN. Panels can be omitted with Strict off. |
| Timber | $82 × A | Light, with lower buckling resistance. Tensile limit 39 × A kN. Maximum A is 2.4. |
| Steel | $228 × A | Stiff, heavy and resistant to buckling. Tensile limit 150 × A kN. Maximum A is 5. |
| Cable | $96 × A | Tensile limit 168 × A kN. Goes slack in compression. Can use raised pins and tower heads. |
| Tower | $500 | A fixed mast pair on a bank or pier. Requires Cables. |

Cliff pins and concrete piers belong to the terrain and are free. Their braces, masts and stays count toward the cap. Turning off all stock leaves only the road. Some combinations are impossible. With Strict on, the HUD warns when even the lightest straight road exceeds the cap. If the search stalls for 12 rounds without a crossing, the HUD suggests changes to the site, materials or load. Savings appear only for designs that crossed, including crossings over budget.

## How the engineer works

1. The spatial neural network in `src/sim/network.hull` takes 16 inputs per bay, including geometry, neighboring supports, load, budget and stock constraints. A 16-unit hidden layer drives 12 outputs. `structure.hull` and `search.hull` propose trusses, stays and curved road profiles.
2. `graph.hull` stores rest positions, fixed seats and individually priced edges. Each graph has room for 65 joints and 144 members. A deck slot corresponds to its left road station. Its right end can span several stations, or the slot can be empty. Other edges can connect arbitrary active joints. Each proposal rebuilds the bill, mass, stiffness, damping and buckling limits.
3. `mutations.hull` tests each installed member for deletion. It also drops pairs, moves or merges joints, changes material, patches the road and sizes individual sections from recorded peak loads. Wider batches can redistribute material across the structure and change the camber in one proposal. After three rounds without a full percentage point of progress, both rulesets try fresh neural weights, deeper arches, under-trusses and heavier sections. With Strict off, once savings on a successful crossing fall below 0.1%, the search keeps the first 576 slots for the champion and assigns the rest to a second lineage with its own graph and weights.
4. `search.worker.ts` owns proposal generation, a separate Wasm slab, a WebGPU device and queue, readback and certification. On systems without worker WebGPU, the same search runs 960 candidates on the canvas device and yields to rendering. An edit cancels the old round. The next request carries the new slab. Only the certified Brain table returns each round.
5. `pack.ts` uploads 16 bytes per graph, 12 per connected joint and 10 per member, plus an 80-byte site record and at most two bytes of padding. It preserves the original float bits of each length and gauge. `assembly.hull` builds adjacency and spring properties on the GPU. `springs.hull` and `swarm.hull` advance the beams, joints and vehicles in order at 720 Hz. Finished bridges idle. The worker queues short submissions in groups so the display can still use the same physical GPU.
6. All four GPU kernels declare Hull `@tune` spaces. The SDK benchmarks 32, 64, 128 or 256 threads and one, two or four rows per invocation on isolated scratch buffers. It caches completed choices by shader, dimensions and environment in IndexedDB when available. The stored champion and the live scene never participate in timing probes.
7. Both widths return 15,360 bytes of results. At 1,920 bridges each result carries only progress and flags. Wasm uses the original exact bill to reconstruct fitness. Completion counters and optional physics samples keep total readback below 16 KiB. `competition.ts` regenerates nominees by seed, generation and index and drives them to completion in Wasm. Until the first crossing, the champion must improve the distance. After a crossing, the search prefers a lower bill, then fewer pieces. Floating-point rounding can change fracture timing. Only a Wasm-verified improvement can become champion.
8. `playback.hull` installs a milestone in lane zero and seeks to the current replay tick. Smaller edits accumulate against the design on stage. The first affordable win always swaps immediately. Automatic laps keep that design until the next milestone or an explicit Replay.

### Five layers

- **Content** in `src/content/` defines material and surface data.
- **Simulation** in `src/sim/` owns the deterministic slab, graph edits, physics and GPU kernel. `chassis.hull`, `forces.hull` and `sections.hull` share geometry, contact and failure laws across Wasm and GPU. A 16-lane lockstep Wasm population remains available for the original neural and live-edit regression fixtures. The headless graph tests run the same full-width proposals and whittling as production, with Wasm evaluating every candidate.
- **Assets** in `src/assets/` loads six GLBs through `parseGlbScene` and cooks them with terrain and bridge parts into an `AssetCatalog` and `MegaBuf`.
- **Rendering** in `src/render/` draws twin trusses, articulated wheels, industrial fittings, editing guides, landscape and shadows. `scene.hull` supplies PBR shading, rapids, wakes and splash rings. The engine supplies clear-day sky, calm ocean grid and particles. Hull emits all WGSL.
- **Host** in `src/host/` streams separate Wasm instances for search and playback. It packs GPU inputs, schedules work and handles the fixed clock, camera rays, sound, controls and HTML/SVG HUD.

Physics uses a longitudinal section with one contact per axle, four or six rendered wheels and twin trusses sharing the load. It omits lateral steering, torsion and independent left/right suspension. The 60 Hz replay clock runs 12 substeps per tick at all speeds. At 16× the host targets 960 ticks per real second and can catch up by 64 ticks per displayed frame. Audio and particle bursts are capped separately. Hidden tabs pause search and replay.

## Assets and verification

```sh
bun run assets
bun run studio
bun run types
bun run check
bun run verify:det
bun run tune:cpu
bun run typecheck
bun run test:sim
bun run test:sweep
bun run build
bun run test:host
bun run test:gpu
bun run capture
bun run vqa
```

- `assets` uses `npx` to run `sculta-3d@0.4.7` and `hullyeah-3d@0.4.0` on each scene in `assets/sculta/`. It preserves parts during welding, fixes normals, packs UVs, generates a 0.48 LOD, validates both levels and checks the cooked catalog. `studio` writes four-view turntables to `.vqa/`.
- `check` checks authored source limits, TypeScript assertions, Hull formatting, the slab budget and both generated shaders. `verify:det` checks byte-level rollback and reset during graph edits and playback.
- `test:sim` checks compiled SIMD, load transfer, shaft and cap collisions, contour clearance, heavy trucks with and without piers, failed price ties, stock masks, budget rejection, graph mutations, exhaustive single-edge deletion, airborne landings, in-flight replacement and byte-identical replay. The 26 m timber fixtures must solve at $11k with Strict off and $18k with Strict on.
- `test:sweep` runs 952 reproducible live edits, 112 impossible caps and ten extra seeds of the $11k timber challenge. The iteration bounds apply to regression tests only.
- `tune:cpu` benchmarks the annotated Wasm mechanics loop on a full trial and verifies each variant against the baseline. The game uses the compiler’s SIMD path without a CPU calibration delay.
- `test:host` uses the production build, Happy DOM and native WebGPU. It exercises controls, ray picking, sound, pause and 4× and 16× crossings. A separate thread loads the built worker, tests unavailable WebGPU, cancels stale work, solves the $11k challenge and checks teardown during readback.
- `test:gpu` compares all 12 workgroup and item combinations bit for bit and checks tuning cache hits. It times complete batches, compares 8,640 standard and 11,520 worker-width crossing and budget verdicts against Wasm, checks direct impacts and section limits, samples loaded midspan motion and tests 16× playback during search. It also checks initialization rollback and resource counts after teardown.
- `studio`, `test:host`, `test:gpu` and `capture` require Node.js and a native Dawn adapter. Timings exclude browser presentation. Offscreen captures show the 3D scene without the HTML HUD.
- `capture` exercises the four vehicles, six presets, material restrictions, a moving pier, impact effects, support picking and an actual sub-$11k GPU winner. `vqa` checks consecutive ticks and sparse keyframes. Compare the trucks in `.vqa/vehicles.png`. Inspect `.vqa/any-percent.png` and `.vqa/any-percent.json` for the crossing, installed graph, bill and event timeline. With FFmpeg installed, `bun run capture --clip` also writes three silent movies in `.vqa/` named `crossing.mp4`, `toolkit.mp4` and `any-percent.mp4`.

### Chrome performance

After `bun run build`, run `bun run perf:chrome` for both scenarios, or append `default` or `any` for one. This command launches real Chrome via `hull-vite perf dist --budget-ms 8.33 --warmup-sec 0.5 --soak-sec 5 --json` with the `--setup-js` hook in `scripts/perf.ts`. The hook waits for the HUD, resets seed 42, verifies the controls, then samples `window.__hullPerf`. It fails if search used the local fallback or if the first certified win did not reach the stage.

Inspect `.vqa/perf-default.json` and `.vqa/perf-any.json`. The **soak** rate excludes warmup. The **overall** rate starts when the challenge is set. **First** marks certification and the immediate swap. **Finish** marks the live rover reaching the bank. **Ready** includes initial loading and tuning before the challenge starts. Frame timing measures unthrottled frame intervals in this harness. A 120 Hz refresh has an 8.33 ms budget.
