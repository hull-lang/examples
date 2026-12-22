// Deterministic test harness for Helm & Hull netcode verification.
// Compiles live sim.hull + mlp_infer.hull to an OS temp cache and provides virtual-clock links.

import { readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { WasmMlpProgramLike } from "@hull-lang/engine/parts/nn/weights";
import type { CompiledHullLayoutLike, CompiledSimProgramLike } from "./backfill";
import type { BinaryTransport, RollbackLayoutLike, RollbackProgramLike, Unsubscribe } from "./client";
import type { RawInput } from "./protocol";
import type { MatchRoom, RoomSocket } from "./room";

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
export const ENGINE_ROOT = resolve(THIS_DIR, "..");
const HULL_BIN = process.env.HULL_BIN ?? resolve(ENGINE_ROOT, "../../hull/zig-out/bin/hull");

export interface SimProgramModule {
  readonly HULL_LAYOUT: CompiledHullLayoutLike;
  readonly WASM_BYTES: Uint8Array;
  readonly createProgram: () => CompiledSimProgramLike & RollbackProgramLike & { readonly disposed: boolean; dispose(): void };
}

export interface MlpProgramModule {
  readonly WASM_BYTES: Uint8Array;
  readonly createProgram: () => WasmMlpProgramLike;
}

export interface NetTestFixtures {
  readonly simMod: SimProgramModule;
  readonly mlpMod: MlpProgramModule;
  readonly goalCaptainBytes: Uint8Array;
  readonly clientLayout: RollbackLayoutLike;
}

let cachedFixtures: Promise<NetTestFixtures> | null = null;

function buildHullWasm(hullRelPath: string, outDir: string): void {
  const res = Bun.spawnSync(
    [HULL_BIN, "build", hullRelPath, "--target=wasm", "--format=esm", `--out=${outDir}`],
    { cwd: ENGINE_ROOT, env: { ...process.env, HULL_NO_DOWNLOAD: "1" }, stdout: "pipe", stderr: "pipe" },
  );
  if (res.exitCode !== 0) {
    throw new Error(`hull build failed for ${hullRelPath}: ${res.stderr.toString()}`);
  }
}

export function loadNetTestFixtures(): Promise<NetTestFixtures> {
  if (cachedFixtures !== null) return cachedFixtures;
  cachedFixtures = (async () => {
    const baseDir = join(tmpdir(), "hull-engine-net-test-v2");
    const simDir = join(baseDir, "sim");
    const mlpDir = join(baseDir, "mlp");
    buildHullWasm("sim.hull", simDir);
    buildHullWasm(resolve(ENGINE_ROOT, "../../hull-engine/parts/nn/mlp_infer.hull"), mlpDir);

    const simMod: SimProgramModule = await import(pathToFileURL(join(simDir, "program.js")).href);
    const mlpMod: MlpProgramModule = await import(pathToFileURL(join(mlpDir, "program.js")).href);
    const goalCaptainBytes = new Uint8Array(
      readFileSync(resolve(ENGINE_ROOT, "ai/goal_captain.bin")),
    );
    const clientLayout: RollbackLayoutLike = {
      layoutHash: simMod.HULL_LAYOUT.layoutHash,
      buildHash: simMod.HULL_LAYOUT.buildHash ?? "0000000000000000",
      totalBytes: simMod.HULL_LAYOUT.totalBytes,
    };
    return { simMod, mlpMod, goalCaptainBytes, clientLayout };
  })();
  return cachedFixtures;
}

export interface MockTransportHandle {
  readonly transport: BinaryTransport;
  readonly sent: ArrayBuffer[];
  readonly unsubCounts: { open: number; message: number; close: number; error: number };
  triggerOpen(): void;
  deliver(buf: ArrayBuffer): void;
  triggerClose(code?: number, reason?: string): void;
  triggerError(err: unknown): void;
}

export function createMockTransport(opts?: {
  readonly autoOpen?: boolean;
  readonly onSend?: (buf: ArrayBuffer) => void;
}): MockTransportHandle {
  let msgHandler: ((data: ArrayBuffer) => void) | null = null;
  let openHandler: (() => void) | null = null;
  let closeHandler: ((code: number, reason: string) => void) | null = null;
  let errorHandler: ((err: unknown) => void) | null = null;
  let readyState = opts?.autoOpen === false ? 0 : 1;
  const sent: ArrayBuffer[] = [];
  const unsubCounts = { open: 0, message: 0, close: 0, error: 0 };

  const transport: BinaryTransport = {
    get readyState(): number { return readyState; },
    send(data: ArrayBuffer | Uint8Array): void {
      if (readyState !== 1) return;
      const copy = data instanceof ArrayBuffer ? data.slice(0) : data.slice(0).buffer;
      sent.push(copy);
      opts?.onSend?.(copy);
    },
    close(code = 1000, reason = ""): void {
      if (readyState === 3) return;
      readyState = 3;
      closeHandler?.(code, reason);
    },
    onMessage(handler): Unsubscribe {
      msgHandler = handler;
      return () => { unsubCounts.message += 1; if (msgHandler === handler) msgHandler = null; };
    },
    onOpen(handler): Unsubscribe {
      openHandler = handler;
      if (readyState === 1) handler();
      return () => { unsubCounts.open += 1; if (openHandler === handler) openHandler = null; };
    },
    onClose(handler): Unsubscribe {
      closeHandler = handler;
      return () => { unsubCounts.close += 1; if (closeHandler === handler) closeHandler = null; };
    },
    onError(handler): Unsubscribe {
      errorHandler = handler;
      return () => { unsubCounts.error += 1; if (errorHandler === handler) errorHandler = null; };
    },
  };

  return {
    transport,
    sent,
    unsubCounts,
    triggerOpen(): void {
      readyState = 1;
      openHandler?.();
    },
    deliver(buf: ArrayBuffer): void {
      if (readyState === 1) msgHandler?.(buf);
    },
    triggerClose(code = 1000, reason = "remote close"): void {
      readyState = 3;
      closeHandler?.(code, reason);
    },
    triggerError(err: unknown): void {
      errorHandler?.(err);
    },
  };
}

interface QueuedPacket {
  readonly deliverAtMs: number;
  readonly buf: ArrayBuffer;
}

export interface VirtualLink {
  readonly socketId: string;
  readonly roomSocket: RoomSocket;
  readonly clientTransport: MockTransportHandle;
  disconnect(): void;
  flush(nowMs: number): void;
}

/** Deterministic virtual-clock FIFO network link between a MatchRoom and a RollbackClient. */
export function createVirtualLink(
  room: MatchRoom,
  socketId: string,
  getNowMs: () => number,
  opts?: { readonly oneWayMs?: number; readonly jitterMs?: number; readonly seed?: number },
): VirtualLink {
  const baseDelay = opts?.oneWayMs ?? 0;
  const jitter = opts?.jitterMs ?? 0;
  let rng = (opts?.seed ?? 0x9e3779b9) >>> 0;
  const nextDelay = (): number => {
    if (baseDelay <= 0 && jitter <= 0) return 0;
    rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
    const u = ((rng >>> 8) / 16777216) * 2 - 1; // [-1, 1)
    return Math.max(0, baseDelay + u * jitter);
  };

  const c2s: QueuedPacket[] = [];
  const s2c: QueuedPacket[] = [];
  let lastC2sAt = -1;
  let lastS2cAt = -1;
  let closed = false;

  const clientTransport = createMockTransport({
    autoOpen: false,
    onSend(buf: ArrayBuffer): void {
      if (closed) return;
      const d = nextDelay();
      if (d <= 0) {
        room.onMessage(socketId, buf);
      } else {
        const at = Math.max(getNowMs() + d, lastC2sAt + 0.01);
        lastC2sAt = at;
        c2s.push({ deliverAtMs: at, buf });
      }
    },
  });

  const roomSocket: RoomSocket = {
    id: socketId,
    send(data: ArrayBuffer | Uint8Array): void {
      if (closed) return;
      const buf = data instanceof ArrayBuffer ? data.slice(0) : data.slice(0).buffer;
      const d = nextDelay();
      if (d <= 0) {
        clientTransport.deliver(buf);
      } else {
        const at = Math.max(getNowMs() + d, lastS2cAt + 0.01);
        lastS2cAt = at;
        s2c.push({ deliverAtMs: at, buf });
      }
    },
    close(code?: number, reason?: string): void {
      if (closed) return;
      closed = true;
      clientTransport.triggerClose(code, reason);
    },
  };

  return {
    socketId,
    roomSocket,
    clientTransport,
    disconnect(): void {
      if (closed) return;
      closed = true;
      room.onDisconnect(socketId);
      clientTransport.triggerClose(1001, "disconnected");
    },
    flush(nowMs: number): void {
      while (c2s.length > 0 && (c2s[0]?.deliverAtMs ?? Infinity) <= nowMs) {
        const pkt = c2s.shift();
        if (pkt && !closed) room.onMessage(socketId, pkt.buf);
      }
      while (s2c.length > 0 && (s2c[0]?.deliverAtMs ?? Infinity) <= nowMs) {
        const pkt = s2c.shift();
        if (pkt && !closed) clientTransport.deliver(pkt.buf);
      }
    },
  };
}

export function tacticalInput(slot: number, tick: number): RawInput {
  const phase = tick + slot * 19;
  const rudder = Math.sin(phase * 0.09) * 0.85 + Math.cos(phase * 0.037) * 0.15;
  const sailCmd = tick % 45 === 5 ? 1 : tick % 90 === 50 ? -1 : 0;
  const aimYaw = Math.sin(phase * 0.06) * 2.4;
  let buttons = 0;
  if (tick % 35 === (slot === 0 ? 10 : 18)) buttons |= 1;
  if (tick % 41 === (slot === 0 ? 22 : 6)) buttons |= 2;
  if (tick % 73 === 30) buttons |= 4;
  if (tick % 110 === (slot === 0 ? 40 : 65)) buttons |= 8;
  return { rudder, sailCmd, aimYaw, buttons };
}
