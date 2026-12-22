// Isolated scratch-dir Hull fault compiler for negative oracle testing (never touches repo files).

import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { resolveHullBin } from "@hull-lang/vite";
import { ENGINE_ROOT, isHelmHullModule, type HelmHullModule } from "./sim-loader.ts";

const SIBLING_HULL = resolve(ENGINE_ROOT, "../../hull/zig-out/bin/hull");
const HULL_BIN =
  process.env["HULL_BIN"] || (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ENGINE_ROOT));
const HULL_ENGINE_DIR = resolve(ENGINE_ROOT, "node_modules/@hull-lang/engine");
const HULL_ENV = { ...process.env, HULL_BIN };

export interface CompiledFaultVariant {
  readonly mod: HelmHullModule;
  readonly cleanup: () => void;
}

/**
 * Mirrors `sim.hull`, `content/`, and `sim/` into an isolated temporary directory with a
 * `.config.hull` pointing `hull-engine` at the local engine package, applies `transformSource`,
 * and compiles Wasm.
 */
export async function compileFaultedSimVariant(
  name: string,
  targetRelPath: string,
  transformSource: (src: string) => string,
): Promise<CompiledFaultVariant> {
  const scratchDir = mkdtempSync(resolve(tmpdir(), `hull-fault-${name}-`));
  try {
    const contentDir = resolve(scratchDir, "content");
    const simSubDir = resolve(scratchDir, "sim");
    mkdirSync(contentDir, { recursive: true });
    mkdirSync(simSubDir, { recursive: true });

    copyFileSync(resolve(ENGINE_ROOT, "content/defs.hull"), resolve(contentDir, "defs.hull"));
    copyFileSync(resolve(ENGINE_ROOT, "sim.hull"), resolve(scratchDir, "sim.hull"));
    writeFileSync(
      resolve(scratchDir, ".config.hull"),
      `config {\n  strict: true\n  packages {\n    "hull-engine": "${HULL_ENGINE_DIR}"\n  }\n}\n`,
      "utf8",
    );

    const simFiles = readdirSync(resolve(ENGINE_ROOT, "sim")).filter((f) => f.endsWith(".hull"));
    for (const f of simFiles) {
      copyFileSync(resolve(ENGINE_ROOT, "sim", f), resolve(simSubDir, f));
    }

    const targetPath = resolve(scratchDir, targetRelPath);
    const origSrc = readFileSync(targetPath, "utf8");
    const mutated = transformSource(origSrc);
    if (mutated === origSrc) {
      throw new Error(`Fault transform "${name}" did not match target code in ${targetRelPath}`);
    }
    writeFileSync(targetPath, mutated, "utf8");

    execFileSync(HULL_BIN, ["build", "sim.hull", "--target=wasm", "--format=esm", "--out=out"], {
      cwd: scratchDir,
      env: HULL_ENV,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });

    const loaded: unknown = await import(`${pathToFileURL(resolve(scratchDir, "out/program.js")).href}?t=${Date.now()}`);
    if (!isHelmHullModule(loaded)) throw new Error(`Faulted build "${name}" failed HelmHullModule check`);
    return { mod: loaded, cleanup: () => rmSync(scratchDir, { recursive: true, force: true }) };
  } catch (err) {
    rmSync(scratchDir, { recursive: true, force: true });
    throw err;
  }
}
