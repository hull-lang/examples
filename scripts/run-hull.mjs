#!/usr/bin/env node
// Resolves the `hull` compiler binary (HULL_BIN env -> sibling ../../hull build -> @hull-lang/vite auto-fetch)
// and executes either `hull ...` or a local command with HULL_BIN injected.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CWD = process.cwd();
const siblingBin = path.resolve(REPO_ROOT, "../hull/zig-out/bin/hull");

async function getHullBin() {
  if (process.env.HULL_BIN && fs.existsSync(process.env.HULL_BIN)) {
    return process.env.HULL_BIN;
  }
  if (fs.existsSync(siblingBin)) {
    return siblingBin;
  }
  const req = createRequire(path.join(CWD, "package.json"));
  const viteMod = await import(req.resolve("@hull-lang/vite"));
  return viteMod.resolveHullBin(CWD);
}

const args = process.argv.slice(2);
if (args.length === 0) {
  console.error("Usage: node ../scripts/run-hull.mjs <hull|cmd> [args...]");
  process.exit(2);
}

const hullBin = await getHullBin();
const env = { ...process.env, HULL_BIN: hullBin };
const [cmd, ...rest] = args;
const exe = cmd === "hull" ? hullBin : cmd;

const res = spawnSync(exe, rest, {
  cwd: CWD,
  env,
  stdio: "inherit",
});

if (res.error) {
  console.error(res.error.message);
  process.exit(1);
}
process.exit(res.status ?? 1);
