# hull-cosmos

Live at **[cosmos.hull-lang.org](https://cosmos.hull-lang.org)** — one canvas, 37 orders of magnitude (`10⁻¹¹ m` to `93 Gly`).

A live WebGPU + Wasm zoom from a carbon nucleus through a diamond lattice, Earth, the Sun, Saturn's 41,000-particle rings, the Milky Way, and the cosmic web into a live-particle **Hull** finale — built with **[Hull](https://hull-lang.org)** (`@compute(64)`, `gpu hull`, `@shared fn`, `@hull-lang/sdk`, `@hull-lang/vite`) and Solid 2.

- **131,072 live GPU particles** (`gpu hull Particles[131072]` — `0 B` of Wasm RAM)
- **~48 KB gzipped** total site (`cosmos.wasm` is `3.6 KB` gzip; zero external fonts or images at runtime)
- **120 Hz Retina** (`2.6–4.2 ms` p95 at `3456×2234`, `0` GPU resource leaks)

> Early showcase — not accepting external PRs yet; issues welcome.

## Controls

- **Scroll / vertical swipe / pinch** (or drag the bottom scale ruler / press arrow keys) to zoom across all 37 orders of magnitude.
- **`Space`** (or the top-left **`play` / `pause`** button) toggles the 37.8 s auto-play loop. **`R`** restarts at the carbon nucleus.
- **Move** the pointer for a 3D magnetic parting wake; **click / tap** anywhere to fire an expanding 3D shockwave through all 131,072 particles (including Saturn's rings, the Milky Way, and the Hull emblem).
- **Drag** to tilt and orbit the 3D camera (springs back smoothly on release).

## Quickstart

```sh
bun install
bun run dev
bun run build   # hull-vite types + tsc + dist/public
bun run qa      # headless Dawn/Metal captures in qa/ (no browser)
```

## Architecture

- `src/cosmos.hull`: single-source kernel — CPU camera track, nucleon springs, Kepler orbits, and `@compute(64)` GPU kernel driving 131,072 particles + 3D hover wake & click shockwave physics.
- `src/render.wgsl` & `src/post.wgsl`: procedural 3D geometry (`vertex_index` spheres, lattice bonds, planet maps, Saturn rings, volumetric galaxy/horizon sheets), additive motion-streaked particles, 3-level HDR bloom, and ACES tone mapping.
- `src/engine.ts`: WebGPU pipelines, `createGpuGraph`, `createMsaaTarget`, `createMipPyramid`, and zero-allocation frame loop (DOM-free so headless Dawn QA runs the exact same code).
- `src/App.tsx` & `src/scale.ts`: Solid 2 mount, pointer/scroll controls, and logarithmic scale ruler.

## License

MIT
