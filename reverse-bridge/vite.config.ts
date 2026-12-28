import { hull } from "@hull-lang/vite";
import { defineConfig } from "vite";

const hullOptions = {
  ...(process.env.HULL_BIN ? { hullBin: process.env.HULL_BIN } : {}),
  check: true,
};

export default defineConfig({
  base: "./",
  plugins: [hull(hullOptions)],
  worker: { format: "es", plugins: () => [hull(hullOptions)] },
  build: {
    target: "es2022",
  },
});
