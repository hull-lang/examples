import { hull } from "@hull-lang/vite";
import solid from "@solidjs/vite-plugin";
import { defineConfig } from "vite";
import { shrinkProgram } from "./scripts/shrink-program.mjs";

export default defineConfig({
  base: "./",
  plugins: [solid(), hull({ check: true }), shrinkProgram()],
  build: {
    outDir: "dist/public",
    emptyOutDir: true,
    target: "es2022",
    minify: "terser",
    terserOptions: { module: true, ecma: 2020, compress: { passes: 3, pure_funcs: ["Object.freeze"] } },
    modulePreload: { polyfill: false },
  },
});
