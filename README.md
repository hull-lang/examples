# Hull Examples

Showcase games and apps built externally on top of [`@hull-lang/engine`](../hull-engine) and [`hull`](../hull).

| Example | Description | Entry |
| :--- | :--- | :--- |
| **`helm-and-hull/`** | 3D naval storm combat (1v1 + 16v16 fleet, GPU-driven indirect WebGPU, Wasm SIMD128 Micro-NN, Cloudflare DO 1v1 rollback netcode) built on `@hull-lang/engine` | `cd helm-and-hull && bun install && bun run dev` |
| **`cosmos/`** | 37-order-of-magnitude WebGPU + Wasm zoom (`10⁻¹¹ m` to `93 Gly`, 131,072 live GPU particles, `@compute(64)`, `gpu hull`, `@shared fn`, 3-level HDR bloom) | `cd cosmos && bun install && bun run dev` |
