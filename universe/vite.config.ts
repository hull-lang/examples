import { hull } from "@hull-lang/vite";
import solid from "@solidjs/vite-plugin";
import { defineConfig, type Plugin } from "vite";
import { sceneParts, writeScene } from "./scripts/assemble-scene-wgsl.mjs";

function sceneAssembly(): Plugin {
  return {
    name: "universe-scene-assembly",
    enforce: "pre",
    // Hull generates declarations during configResolved, before buildStart.
    config() { writeScene(); },
    buildStart() {
      writeScene();
      for (const file of sceneParts) this.addWatchFile(file);
    },
    configureServer(server) {
      writeScene();
      server.watcher.add(sceneParts);
    },
    watchChange(id) {
      if (sceneParts.includes(id)) writeScene();
    },
  };
}

// Generated layouts and @shared functions repeat across entry points.
// Store each distinct string once. Keep reflection and tune markers intact.
function shareHullPrelude(): Plugin {
  const prefix = "virtual:universe-wgsl/";
  const blocks: string[] = [];
  const intern = (text: string) => {
    const index = blocks.indexOf(text);
    return prefix + (index >= 0 ? index : blocks.push(text) - 1);
  };
  return {
    name: "universe-hull-prelude",
    apply: "build",
    buildStart() { blocks.length = 0; },
    resolveId(id) { return id.startsWith(prefix) ? "\0" + id : null; },
    load(id) {
      if (id.startsWith("\0" + prefix)) {
        const block = blocks[Number(id.slice(1 + prefix.length))];
        if (!block) throw new Error("Missing Hull shader prelude");
        return "export default " + JSON.stringify(block);
      }
    },
    transform(source, id) {
      if (!source.startsWith("const code = ") || !source.includes("fn planet_height(")) return;
      const end = source.indexOf(";\nexport default code;");
      if (end < 0) throw new Error("Unexpected Hull shader module");
      const shader: string = JSON.parse(source.slice("const code = ".length, end));
      const first = shader.indexOf("fn _hull_hash_u32");
      const last = shader.indexOf("@group(", first);
      if (first <= 0 || last < first) throw new Error("Missing shared Hull shader functions");
      const layout = intern(shader.slice(0, first));
      const math = intern(shader.slice(first, last));
      let wgsl = shader.slice(last);
      // Hull has already removed comments and compacted punctuation.
      // Leave tune templates verbatim. Shorten only local let names,
      // reserving every interface, field, type and function name.
      if (!wgsl.includes("@hull-tune")) {
        const locals = new Set(Array.from(wgsl.matchAll(/\blet \w{3,}/g), m => m[0].slice(4)));
        const used = new Set(shader.match(/\b\w+\b/g));
        let depth = 0;
        let inFunction = false;
        for (const token of wgsl.matchAll(/\b\w+\b|[{}]/g)) {
          const word = token[0];
          if (word === "fn") inFunction = true;
          else if (word === "{") depth++;
          else if (word === "}") {
            if (--depth === 0) inFunction = false;
          } else if (!inFunction || !depth || wgsl[token.index - 1] === "." || wgsl[token.index + word.length] === "(") {
            locals.delete(word);
          }
        }
        const aliases = new Map<string, string>();
        let index = 0;
        for (const name of locals) {
          let alias;
          do alias = "Z" + (index++).toString(36); while (used.has(alias));
          aliases.set(name, alias);
        }
        wgsl = wgsl.replace(/\b\w+\b/g, name => aliases.get(name) ?? name)
          .replace(/(?<=[\w)\]]) +(?=[+*=\/-])|(?<=[+*=\/-]) +(?=[\w(])/g, "");
      }
      // Cache the large scene shader independently. Its generated layout,
      // shared math and reflection still come from the same Hull build.
      if (id.endsWith("/shaders/scene.wgsl")) {
        const ref = this.emitFile({ type: "asset", name: "scene.wgsl", source: wgsl });
        return `import layout from "${layout}";\nimport math from "${math}";\nexport const bodyUrl = import.meta.ROLLDOWN_FILE_URL_${ref};\nconst code = layout + math${source.slice(end)}`;
      }
      const body = JSON.stringify(wgsl);
      return `import layout from "${layout}";\nimport math from "${math}";\nconst code = layout + math + ${body}${source.slice(end)}`;
    },
  };
}

export default defineConfig({
  base: "./",
  plugins: [sceneAssembly(), solid(), hull({ check: true, shakeWasm: { stripSimd: true, stripColumns: true } }), shareHullPrelude()],
  build: {
    outDir: "dist/public",
    emptyOutDir: true,
    target: "es2022",
    minify: "terser",
    terserOptions: { module: true, ecma: 2020, compress: { passes: 3, pure_funcs: ["Object.freeze"] } },
    modulePreload: { polyfill: false },
  },
});
