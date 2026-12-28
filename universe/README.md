# Universe

[Launch Universe](https://hull-lang.github.io/examples/universe/) · [Ice ridges](https://hull-lang.github.io/examples/universe/?w=a5881NE) · [Lava fields](https://hull-lang.github.io/examples/universe/?w=aJ881OI) · [Pulsar](https://hull-lang.github.io/examples/universe/?w=co481H8)

![Lava rivers wind through dark mountains beneath a blue-white star and sweeping planetary rings](public/og.png)

A **2⁹⁶-star** procedural universe shell built in [Hull](https://hull-lang.org) — **~221 KB gzipped**, **0 external assets**, **120 Hz Retina** (`1.25–4.46 ms` GPU p95 at `3456×2234`, `0` GPU leaks). Fork it and turn it into your own game.

Every browser starts on its own random home planet (persisted locally via `localStorage`), or opens any shared `?w=` world & exact-view link directly. Drag or click to steer 360°, fly straight into the waves to dive underwater, hold **Shift** to boost across space, press **P** for a clean HUD-free screenshot, or press **M** to open the 3D Spiral Galaxy Map.

## Fork it — build a game out of this shell

Clone this repo, install the Hull skills, and point your coding agent at `universe/`. The planetary terrain (`src/sim/terrain.hull`), flight physics (`src/sim/flight.hull`), ocean FFT (`src/shaders/ocean_fft.wgsl`), and galaxy map (`src/sim/galaxymap.hull`) are already wired, deterministic, and gated for 120 Hz.

```sh
git clone https://github.com/hull-lang/examples.git
cd examples/universe
npx skills add hull-lang/skills
bun install
bun run dev
```

Copy any starter prompt below into Claude Code, Codex, or Antigravity:

- **Space trader & bounty hunter:**
  > Fork `universe/` into a space-trading and bounty game. Add a deterministic `Stations` SoA table in `src/sim/` that places orbital trade hubs around habitable worlds, a cargo manifest + commodity price table derived from each planet's climate and minerals, and docking rings rendered in `src/shaders/scene/`. Keep `hull check --budget` and `bun run bench:profile` green.
- **Surface rover & base builder:**
  > Add a landable rover mode to `universe/`: when altitude drops below 20 m and the player presses `L`, transition from flight to a 6-wheel suspension vehicle using `planet_height()` from `src/sim/terrain.hull` for wheel-ground contact. Let the player place solar beacons on any planet and persist them per `?w=` world seed.
- **Multiplayer canyon racing (`--target=sim`):**
  > Turn `universe/` into a deterministic canyon time-trial and ghost-racing game. Add a `Gates[64]` ring-course generator along planetary canyons in `src/sim/`, record compact 120 Hz input logs for ghost replays, and verify bit-exact rollback with `hull run src/sim/main.hull --rollback-check`.
- **Living worlds & exoplanet field guide:**
  > Build an exoplanet survey game on top of `universe/`'s existing `Bodies.life_tier`, `flora_kind`, and `has_reef` habitat fields. When the player scans a world (`C`) or dives underwater, log discovered species, minerals, and atmospheric spectra into a local field guide and spawn stylized procedural flora or reef colonies in `src/shaders/scene/`.
- **Orbital photo safari:**
  > Expand `universe/`'s photo mode (`H` / `P`) into a photography challenge game: generate deterministic missions ("capture a binary eclipse from an oceanic moon", "photograph an aurora over glacial ridges"), score framing and lighting from the `Flight` and `Bodies` SoA tables, and export postcard PNGs with exact `?w=` links.

## Flight deck

| Input | Action |
| --- | --- |
| Drag or click / Esc | Steer 360° / release pointer |
| W A D or Arrows / Scroll | Forward, strafe, and throttle |
| S or Down Arrow | Brake smoothly to hover (0 m/s) |
| Space / Ctrl | Move vertically up / down |
| Shift | Boost (afterburner / supercruise / interstellar) |
| Click pip / Tab | Lock the next visible body in this system |
| C | Scan local system planets |
| M | Open or close the galaxy map |
| P | Save a clean HUD-free PNG screenshot |
| H | Toggle photo mode (hides HUD; click camera icon or press P to capture) |
| ? | Show or hide the controls |

On touch devices, flight shows a compact left-thumb **camera joystick** (360° steering), right-thumb **Scan**, **Map**, **Camera**, **Share**, **Photo mode**, and **Mute** buttons, a **Cruise** toggle (continuous boost/supercruise), and multi-touch canvas steering. Click **Share** to copy a link preserving your exact planet location and camera angle.

To fly to another star, head away from the planet and hold **Shift** (or toggle **Cruise** on touch). Above six body radii of altitude, centre a star in the sight. The teal reticle and name identify the target. Keep thrust on for automatic braking as the system resolves. Steer or strafe to leave the approach. The speed limit rises to four light-years per second between systems.

From a star, look for the sunlit points marked by diamonds. Aim at a planet, click its diamond or press **Tab** to cycle visible targets. Hold **Shift** to follow the lock and brake into parking orbit. Steer to release the lock or press **Space** to brake early. The diamonds disappear at 35 km and below, on the map and in Photo Mode.

### Galaxy map

| Input | Action |
| --- | --- |
| Drag | Orbit 360° with a mouse or one finger, including through both poles |
| Space + Drag / Two-finger drag | Pan in the view plane |
| Scroll / Pinch | Zoom |
| System details | Collapse the inspector to a pill or expand it again |

Shift, right-button, middle-button and two-finger drags also pan. WASD or the arrows move through the chart. Click a star in a spiral arm and zoom in to survey its neighbours. Select a planet, or press Enter or double-click the system to jump to its first planet. The map closes as the cockpit turns toward the destination. The drive then accelerates and brakes into orbit.

Map previews render stars in true spectral color and show each planet’s name and orbital distance in AU.

| Destination | Link |
| --- | --- |
| Ringed giant | `?w=aZ881PM` |
| Zaimalon II bay | `?w=S8M_1FHoJ5Y` |
| Pulsar | `?w=co481H8` |
| Spore front | `?w=anY81G8` |
| Dust wall | `?w=SqjD1FHoJ6o` |
| Rain over open water | `?w=S1481FHoJ6o` |
| Karst spires in rain | `?w=aLE81Ow` |
| O-class photosphere | `?w=Mns-QhjMJCXMr8DfP20` |
| Hot giant | `?w=Stw91FHoJ8A` |

A `?w=` link encodes the sector and destination losslessly (for example, `?w=YZ881Hs` starts at a rocky moon, `?w=c5881Ek` visits the blue companion, and `?w=co481H8` visits a pulsar). Click **Share** to generate a `?w=` link that also preserves your exact location, camera angle, and time of day.

## Run locally

Use Bun, Node 22.12+ and a WebGPU-capable device. The repository wrapper uses `HULL_BIN`, then a sibling Hull build, then the compiler resolver from `@hull-lang/vite`. Run these commands from `universe/`.

```sh
export HULL_BIN="$HOME/.cache/hull/bin/0.12.1/hull"
bun install --frozen-lockfile
node ../scripts/run-hull.mjs hull --version  # 0.12.1
bun run dev
```

## How the flight works

- [Universe](src/sim/universe.hull) seeds each of **2⁹⁶** integer addresses. Each system has one star or a binary pair, three to six planets and up to two moons per planet. [Cruise](src/sim/cruise.hull), the [chart](src/sim/galaxymap.hull) and the sky use the same sector offsets. Both the chart and the flight frame wrap at the signed integer limits. [Names](src/navigation.ts) combine a 20-bit phonetic stem with a 12-bit catalogue designation.
- [Flight](src/sim/flight.hull) carries a local tangent frame and a separate radial height in kilometres. [Guidance](src/sim/guidance.hull) handles climbs, skims and dives. [Transit](src/sim/transit.hull) rebases the frame during transfers. The ship brakes near hot stars and can skim at 1.32 stellar radii. Gas pressure lifts it inside giant cloud decks. Simulation runs at 120 Hz.
- [Terrain](src/sim/terrain.hull) defines signed elevation once. Hull emits `planet_height` for Wasm and WGSL. The [planet decoder](src/sim/planet_nn.hull) supplies seven terrain weights and a warp factor. Rotated 3D gradients and cellular drainage act on the whole sphere. Slope controls erosion, sediment and dune relief. Impacts, volcanic shields and stepped caprock alter the actual elevation. Camera clearance, quadtree patches and distant continents all sample that same function. A tile address includes the full sector, body, cube face and position at its level of detail. The [quadtree](src/sim/quadtree.hull) emits leaves in face and Morton order. The GPU keeps that order for land, shadow, sea and reflection draws so adjacent patches shade shared edges consistently.
- [Materials](src/shaders/materials.wgsl) bake on arrival at a rocky body and when its living cover changes. Four mipmapped layers store linear albedo, roughness, tangent normals and cavity visibility. The [terrain pass](src/shaders/scene/terrain.wgsl) blends rotated samples on a triangular grid and shades them with GGX under each star. The orbital and ground shaders use the same mineral, snow and coastline fields. Patches store four-direction sky visibility. Near shadows use a rotated Poisson filter and fade into four sunward relief probes.
- The [atmosphere](src/shaders/atmosphere.wgsl) uses [Hillaire’s scattering model](https://sebh.github.io/publications/egsr2020.pdf). A new atmosphere needs two static tables for transmittance and multiple scattering. Each visible frame updates sky radiance and a 32³ volume of light and transmission along camera rays. The four half-float RGBA tables occupy 554 KiB of texels. Distant bodies draw from their own optical depths. Ocean reflections and Snell’s window share the same sky, stars, auroras and cloud columns.
- [Clouds](src/shaders/scene/sky_clouds.wgsl) cast shadows on land and water by sampling the same density field along the light path. Above 36 km, the reflection target stores filtered orbital elevations. The shader samples the height function again at full resolution where a pixel crosses the coast or silhouette. Clouds use one 3D density field from orbit to the surface. Each cloud column shares a pressure sample. Rain integrates up to eight jittered samples below the 3.8 km cloud base. The curtains, drops and splash rings share a storm field. In dry air the march takes 2.5 steps at a time and backtracks 1.5 steps on re-entry. Terrain and water depth limit the march. One ray per 2×2 block refreshes a pair of alternating cloud textures. Camera reprojection uses the scattering distance and rejects incompatible depths. A bilateral filter resolves the result at display resolution. A camera cut or time seek refreshes the whole cloud texture. [The final pass](src/shaders/post.wgsl) adds bloom and applies AgX tone mapping.
- [Water](src/shaders/ocean_fft.wgsl) uses a 256-point radix-4 Stockham transform. Local gravity and surface tension set the dispersion relation. Short waves spread over a wider range of directions than waves at the spectral peak. The renderer skips the finer two bands as their surface detail and caustics fade with altitude. The filtered wave slopes and curvature drive shaft refraction and chromatic caustics. Each focus widens with the refracted stellar disc and the pixel footprint. Once a transform finishes, its two scratch textures hold the wave curvature field and refracted light at four distances. The seabed and water surface share these samples. The renderer separates the local offset from the planet-scale origin before wrapping each wave band. This preserves centimetre-scale reflections and splash rings during low passes.
- [Airflow](src/shaders/scene/sky_clouds.wgsl) evaluates wind directly from time and the curl of a field built from the [cell volume](src/shaders/weather.wgsl). [Particles](src/sim/particles.hull) sample moving storm cells for rain, snow, dust, ash, spores, methane drizzle and sulfur mist. Marine snow and spray stay in planet coordinates. Warp streaks use a shared flight phase. Each dispatch reconstructs the particles without reading their previous positions or phases.
- [Rings](src/shaders/scene/stars_giants.wgsl) use a banded optical depth profile. [Ice fog](src/shaders/scene/sky_clouds.wgsl) integrates a short path through the ring plane. The [dust particles](src/sim/particles.hull) orbit at an angular speed proportional to radius raised to −3/2.
- [Web Audio](src/audio.ts) synthesizes wind, surf, submerged currents, splash, engine hum, warp and supercruise. The current body supplies wind frequency, resonance and surf depth.
- [The renderer](src/engine.ts) loads one flight Wasm module and one external scene shader. The GPU generates material and volume textures. [Startup](src/compute.ts) tunes the compute and Wasm kernels on scratch data. [Resources](src/resources.ts) select a 288 MiB mobile budget, smaller volume and shadow maps and one sample per pixel. Mobile DPR is capped at 1.5. Desktop uses one sample per pixel at up to 2× DPR with directional edge filtering. Set `UNIVERSE_MSAA=4` for the four-sample Dawn benchmark. [Graphics](src/graphics.ts) compiles six to eight pipelines at a time. The [cockpit](src/App.tsx) uses Solid 2.

The renderer owns the frame clock and uploads. [Arrival](src/arrival.ts) stages the terrain atlas and tracks changes to the biosphere data. [Frame passes](src/frame-passes.ts) dispatch the active compute and render work. Both use the same resources.

Edit the six [scene modules](src/shaders/scene/). Vite assembles them into `src/shaders/scene.wgsl` on startup, change and build. Run `bun run shaders` before a direct Hull shader check. The bundle check compares the generated file byte for byte and verifies that only one external scene shader ships.

## Worlds and guidance

[System generation](src/sim/astrophysics.hull) adds far-field stellar luminosities. Radius and bulk density give mass and surface gravity. Absorbed light and internal heat set the [equilibrium temperature](https://sites.astro.caltech.edu/ay1/Ay1_Lecture6.pdf#page=36). Moons use [synchronous eccentricity tides](https://pmc.ncbi.nlm.nih.gov/articles/PMC10558398/) with a seeded dissipation factor `k₂/Q`.

Physical distances in AU drive climate. Flight uses `r_clear + k × AU^0.72` in kilometres. The inner clearance accounts for the stellar system. The outer orbit sets the compression factor. Each moon orbits at 3.40–5.67 parent radii. The generator limits a moon’s orbital separation to 48% of the parent’s Hill radius at periastron and its apoapsis to 49%. Every tick evaluates `M₀ + n × time` and two Newton iterations of Kepler’s equation. This makes backward seeks independent of frame history. The display clock accelerates orbital motion. [Rings](src/sim/stellar.hull) need a Hill radius over twelve times the fluid Roche limit. An early satellite must cross the disruption radius. Giant rings also require a temperature below 170 K.

The [Jeans parameter](https://sseh.uchicago.edu/doc/Catling_and_Kasting_ch_5.pdf#page=12) sets gas loss for a nitrogen or hydrogen envelope. The retained column sets surface pressure. A grey greenhouse model raises the surface temperature. A constant-latent-heat Clausius–Clapeyron approximation tests the [water](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=4) and [methane](https://webbook.nist.gov/cgi/cbook.cgi?ID=C74828&Mask=4) phase windows above their triple points. Exposed solvent evaporates at a rate limited by vapour supply and absorbed stellar and tidal power. Rainout limits cloud cover. Subtropical subsidence thins the deck between equatorial and mid-latitude banks. Silicate flows supply neither. Giant atmospheres use a separate cloud deck. The [giant palette](src/sim/palette.hull) blends ammonia, water, clear and incandescent atmospheres with temperature. Methane-rich planets have their own hue and haze. Mass and seeded samples vary the jets, storms, polar hexagons and thermal glow. The escape timescale, opacity law and habitat thresholds are game parameters.

[Habitability](src/sim/biosphere.hull) combines a smooth three-dimensional galactic field with available solvent, insolation, tides, gas retention and magnetic shielding. The four outcomes are bare minerals, microbial crust, flora or reefs, and complex fauna. Open liquid, usable land and atmospheric lift gate sea, land and sky independently. These are habitat classifications. They drive the survey data, surface colours and weather. The renderer draws terrain, water, skies and particles directly. The [distribution check](scripts/check-universe-stats.mjs) samples 8,192 non-origin sectors across all 512 offsets of the field lattice. It checks phase boundaries, evaporation, cloud cover, weather, habitability, orbital positions and latent samples against double-precision calculations. The [results](qa/universe-stats.json) separate planets and moons and include all seven inhabited niche combinations and the eight mineral palettes.

The planet decoder uses [eight-dimensional shell samples](src/shared/sampling.hull) of radius 1.5–2.2. Integer R₂ steps stratify successive body slots. Each body starts with `bio_seed` equal to its physical `key`. Changing `Bodies.bio_seed` refreshes the habitat flags, pigments, surf and spore fronts. The physical key keeps the geology and orbits fixed. The offline sequence stays unchanged when the seeds match. The planet network has 32 outputs for terrain, material response, water, weather, aurora and sound.

[Arrivals](src/sim/arrival.hull) rank candidate views once. A jump scores candidates over the final 65 ticks at the predicted crossing time. The renderer bakes at most 416 terrain tiles per frame, starting with the visible tiles. For a fixed arrival view the atlas is ready in one to three frames. `bun run test:arrivals` compares each staged terrain sample against a single GPU dispatch. Clear skies skip cloud integration. Dry terrain skips the wave transforms. [The arrival-glide pilot](src/sim/pilot_nn.hull) samples seven terrain rays per tick during initial arrival skims inside the existing clearance limits until manual takeover.

The offline trainers regenerate packed Hull weights from fixed seeds. The pilot and vista checks use separate training and evaluation sectors. The fuzzer evolves control inputs across cliffs, coronas, waterlines, moon transfers, cloud decks and signed sector boundaries. It replays every flight and compares both the slab hash and the full bytes.

```sh
node ../scripts/run-hull.mjs node scripts/train-planet-vae.mjs
node scripts/train-pilot.mjs
node scripts/train-vista.mjs
bun run fuzz
```

## Verification

Run the simulation, production and render checks from this directory.

```sh
node ../scripts/run-hull.mjs hull fmt --check src/*/*.hull
bun run shaders
node ../scripts/run-hull.mjs hull check --budget src/sim/main.hull
node ../scripts/run-hull.mjs hull check --wgsl --json src/shaders
node ../scripts/run-hull.mjs hull run src/sim/main.hull --reset-leak-check='reset:step(0.008333333)' --rollback-check='reset:step(0.008333333):120:16' --json
node ../scripts/run-hull.mjs hull run src/sim/main.hull --call=reset --call='step(0.008333333)*16' --tune --json
bun run test
bun run test:cruise --all-stars
bun run typecheck
bun run build
bun run smoke
bun run test:cockpit
bun run test:arrivals
bun run test:bio-seed
bun run test:mobile-tier
bun run test:shadow-cull
bun run test:ocean
bun run test:universe
bun run test:target2
bun run test:gpu
bun run fuzz
bun run bench:profile --out=qa/profile-t2.json
node scripts/bench-profile.mjs --compare qa/profile-t1.json qa/profile-t2.json
bun run qa:target2
bun run qa:target2 --stellar
node ../scripts/run-hull.mjs node scripts/qa-target3.mjs
bun run qa --compact --width=832 --motion
bun run qa
bun run qa:tour
bun run qa:tour --serial
bun run qa:movies --timing
bun run qa:movies
bun run qa:pass
```

`test` exercises the Wasm simulation, address replay, chart movement, controls, tours, transfers, thermal limits and CPU schedules. `--all-stars` also flies to each system in the visible neighbourhood from the origin using manual boost. `build` checks relative URLs, exact shader assembly, fewer than 4,800 scene lines and a single Wasm module. The single JS entry must gzip below 120,000 bytes and the full page below 240,000 bytes. Run the profile after the build. It checks WGSL diagnostics, the 64-scalar compute limit and five flight views at both resolutions. Supply two saved profiles to compare builds. `smoke` checks Vite’s HTTP endpoints. `test:ocean` checks cascade dispatch on ascent and descent and compares both GPU transform axes with a double-precision inverse DFT. Run `test:cockpit` after the build to exercise the minified app with a Node DOM and a real Dawn device.

`test:target2` checks GPU parity, arrival textures, cloud depth, material repetition and descent boundaries without writing images. It compares transmittance with a double-precision reference on nine bodies. `qa:target2` captures the [twelve world views](qa/target2/) at 1600×900. Add `--stellar` for the [six eclipse and star views](qa/target2b/). The capture script compares two renders of each frozen view byte for byte before writing the PNG. Pass two-digit shot numbers to repeat specific views.

The GPU suites need the optional `webgpu` package and FFmpeg on PATH. Full QA also needs timestamp queries. It compares 4,208,640 terrain samples and 13,824 stars between Wasm and WebGPU, checks 12 particle schedules on 22 workloads and tests sector crossings, eclipses, shadow stability and ocean and rock repetition. It verifies exact shared patch edges, terrain shadow coverage, ring particle motion and byte-identical particle buffers after a seek. The checks cover all four life tiers and all seven weather types. It captures 48 views at 1600×900, assembles a [20-view contact sheet](qa/contact-sheet.png) and checks moving frames with `hull vqa`. The flicker limit is 0.8%.

The [descent sequence](qa/cloud-descent.png) follows one coast through the cloud deck. The suite compares cloud columns at two times over four worlds, checks water and methane rain against their parent clouds, probes both sides of the rendering boundaries and checks individual depth samples at the [karst skyline](qa/49-karst-cloud-depth.png), a [fjord ridge](qa/67-fjord-cloud-depth.png) and a ring crossing a gas giant’s cloud deck. The [giant strip](qa/giant-diversity.png) shows six envelopes. Six strafe tests, including a [submerged shelf](qa/68-strafe-d-shelf-held.png), compare the same view with live, zero and reversed camera velocity during acceleration and sustained movement.

`qa:tour` renders all 10,080 ticks of the first 84 seconds of the Grand Tour at each resolution, including warp and landing in the next system. The CPU can prepare the next frame while the GPU draws the current one. Each submission waits for the previous one to finish. `--serial` waits before the next simulation tick as well. The [tour](qa/tour.json) and [serial](qa/tour-serial.json) reports check the budgets in 90-frame windows. Throughput excludes display synchronization.

See [qa/report.json](qa/report.json) for timing, motion, error and resource counts. Each scene has 90 timed frames per resolution. The GPU interval runs from the first pass start to the final pass end. The p95 limits are 3 ms at 1600×900 and 6.5 ms at 3456×2234, with a separate 4.5 ms limit on the Retina scene pass. Wall time includes submission and queue completion. Both exclude PNG capture and timestamp readback. The capture process starts with a 256 MiB old generation for Dawn’s queue callbacks and measures cold arrivals before PNG and motion readbacks. The separate Retina arrival gate records the first frame of a sector crossing, cold planet switches, cloud entry, surface flight and a dive. It fails on a single GPU or wall interval above 1/120 second, a GPU p95 of 5.5 ms or more, or arrival work of 1 ms or more. It counts duplicate buffer writes, synchronous reads and bind-group creation during flight. These offscreen timings depend on the adapter and system load.

`qa:movies --timing` replays all 9,090 camera poses at each target resolution. It queues four frames at a time and measures one game view per pose, including the first view after resize. The [timing report](qa/movies/timing.json) checks the GPU and scene limits across every rolling window of 90 consecutive poses. It records each leg’s p95, peak and the pass times for any frame over 8.33 ms. The separate video run adds the chart dissolve, telemetry, pixel readbacks and encoding.

`qa:movies` renders [five 1920×1080 H.264 flights](qa/movies/storyboard.jpg) into `qa/movies/` at 30 fps. It uses `node-web-audio-api` during capture to synthesize engine sound, wind, waves, splash and warp from each frame’s flight data. FFmpeg adds the 48 kHz AAC track without re-encoding the video. Each frame advances two ticks on one uninterrupted 120 Hz flight clock, giving half-speed playback. The surface route climbs over a bay. The dive follows the submerged shelf into a cove. The binary flight passes the companion, crosses the ring plane and descends into the giant’s cloud deck. The warp flight dissolves into a live chart at the arrival address.

The suite tracks the same shoreline through descent. It checks terrain clearance, the waterline crossing, binary parallax, giant approach, dust orbits, the cloud pass and warp arrival. FFprobe checks every presentation timestamp. FFmpeg decodes all video and audio samples to check movement, sound levels and duration. It produces [frame sheets](qa/movies/review/). See [qa/movies/report.json](qa/movies/report.json) for the flight telemetry.

Use `bun run qa:pass` to capture all stills and movies from one production build. It runs `qa` and `qa:movies` with the same capture ID. It checks source and build hashes after both phases, verifies output freshness and writes the SHA-256 manifest to [qa/pass.json](qa/pass.json).

For focused checks, filter by part of a scene or movie name. Set `UNIVERSE_QA_DIR` to keep a run in its own folder under `qa/`.

```sh
bun run qa surface-canyon underwater-reef --motion --bench
bun run qa orbit-rings --sky --descent --eclipse
UNIVERSE_QA_DIR=target1 bun run qa 1-surface-canyon 2-underwater-reef 4-orbit-rings
bun run qa galaxy-map --motion --compact --width=832
bun run qa:movies underwater
```

## License

[MIT](LICENSE)
