import binaryen from "binaryen";

/** Size-optimizes a Wasm binary. Float semantics stay strict. */
function shrinkWasm(bytes) {
  const module = binaryen.readBinary(bytes);
  try {
    module.setFeatures(binaryen.Features.All);
    binaryen.setOptimizeLevel(2);
    binaryen.setShrinkLevel(2);
    module.optimize();
    module.optimize();
    if (!module.validate()) throw new Error("binaryen produced an invalid module");
    return module.emitBinary();
  } finally {
    module.dispose();
  }
}

/**
 * Build-time cleanup of the program module that `@hull-lang/vite` emits:
 * - runs the kernel Wasm through binaryen,
 * - drops the per-column layout tables, which neither the SDK nor this app reads,
 * - drops the `prog.simd` getter and its helper binary, which this app does not use.
 */
export function shrinkProgram() {
  return {
    name: "cosmos-shrink-program",
    apply: "build",
    enforce: "post",
    transform(code, id) {
      if (!id.endsWith(".hull?wasm")) return null;
      const out = code
        .replace(/columns: Object\.freeze\(\{.*\}\)(?= \}\),?$)/gm, "columns: {}")
        .replace(/^const _simdB64 = .*\n/m, "")
        .replace("_dec(_simdB64)", "new Uint8Array(0)")
        .replace(/^    get simd\(\) \{\n[\s\S]*?^    \},\n/m, "")
        // Only the QA bundle inlines the kernel. The site build emits a file.
        .replace(/^const _b64 = "([^"]+)";$/m, (_, text) => {
          const bytes = shrinkWasm(Buffer.from(text, "base64"));
          return `const _b64 = "${Buffer.from(bytes).toString("base64")}";`;
        });
      if (/columns: Object|_simdB64|get simd/.test(out)) this.error("The generated program changed shape. Update scripts/shrink-program.mjs.");
      return { code: out, map: null };
    },
    generateBundle(_, bundle) {
      for (const asset of Object.values(bundle)) {
        if (asset.type === "asset" && asset.fileName.endsWith(".wasm")) asset.source = shrinkWasm(asset.source);
      }
    },
  };
}
