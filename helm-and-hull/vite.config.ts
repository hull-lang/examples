import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { basename, resolve } from "node:path";
import { hull } from "@hull-lang/vite";
import { defineConfig, type Plugin } from "vite";

const SAFE_CAPTURE_NAME = /^[A-Za-z0-9._-]+\.json$/;
let captureSeq = 0;

function extractTickFromPayload(parsed: unknown): number {
  if (typeof parsed !== "object" || parsed === null) return 0;
  if ("endTick" in parsed && typeof parsed.endTick === "number" && Number.isFinite(parsed.endTick)) {
    return Math.max(0, Math.floor(parsed.endTick));
  }
  if ("tick" in parsed && typeof parsed.tick === "number" && Number.isFinite(parsed.tick)) {
    return Math.max(0, Math.floor(parsed.tick));
  }
  return 0;
}

function resolveUniqueCaptureName(
  capturesDir: string,
  headerValue: string | string[] | undefined,
  parsed: unknown,
): string {
  captureSeq += 1;
  const rawHeader = Array.isArray(headerValue) ? headerValue[0] : headerValue;
  const trimmed = typeof rawHeader === "string" ? basename(rawHeader.trim()) : "";
  const candidate = SAFE_CAPTURE_NAME.test(trimmed)
    ? trimmed
    : `felt-bad-${extractTickFromPayload(parsed)}-${Date.now()}.json`;

  if (!existsSync(resolve(capturesDir, candidate))) {
    return candidate;
  }
  const stem = candidate.slice(0, -".json".length);
  return `${stem}-${captureSeq}.json`;
}

function feltBadDevMiddleware(): Plugin {
  return {
    name: "hull-engine:felt-bad-capture",
    configureServer(server) {
      server.middlewares.use("/__felt_bad", (req, res, next) => {
        if (req.method !== "POST") {
          next();
          return;
        }
        const chunks: Buffer[] = [];
        let total = 0;
        const maxBytes = 8 * 1024 * 1024;
        req.on("data", (chunk: Buffer) => {
          total += chunk.byteLength;
          if (total <= maxBytes) chunks.push(chunk);
        });
        req.on("end", () => {
          if (total > maxBytes) {
            res.statusCode = 413;
            res.setHeader("Content-Type", "application/json");
            res.end(JSON.stringify({ ok: false, error: "Payload too large" }));
            return;
          }
          try {
            const text = Buffer.concat(chunks).toString("utf8");
            const parsed: unknown = JSON.parse(text);
            const capturesDir = resolve(process.cwd(), "captures");
            mkdirSync(capturesDir, { recursive: true });
            const filename = resolveUniqueCaptureName(
              capturesDir,
              req.headers["x-capture-filename"],
              parsed,
            );
            const relPath = `captures/${filename}`;
            writeFileSync(resolve(capturesDir, filename), `${JSON.stringify(parsed, null, 2)}\n`, "utf8");
            res.statusCode = 200;
            res.setHeader("Content-Type", "application/json");
            res.end(JSON.stringify({ ok: true, path: relPath }));
          } catch (err) {
            const message = err instanceof Error ? err.message : String(err);
            res.statusCode = 400;
            res.setHeader("Content-Type", "application/json");
            res.end(JSON.stringify({ ok: false, error: message }));
          }
        });
      });
    },
  };
}

export default defineConfig({
  plugins: [
    hull({
      hullBin: process.env.HULL_BIN || resolve(process.cwd(), "../../hull/zig-out/bin/hull"),
      check: true,
      dts: false,
    }),
    feltBadDevMiddleware(),
  ],
  server: {
    fs: {
      allow: [
        resolve(process.cwd()),
        resolve(process.cwd(), "../../hull-engine"),
        resolve(process.cwd(), "../../hull"),
      ],
    },
  },
  build: {
    outDir: "dist/app",
    emptyOutDir: true,
    target: "es2022",
  },
});
