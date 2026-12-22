// Thin Cloudflare Worker + Durable Object WebSocket adapter.
// Delegates 100% of game/room logic to ../../room.ts; zero hot-path storage writes.

import simWasm from "../../../../../dist/helm-and-hull/program.wasm";
import goalCaptainBin from "../../../ai/goal_captain.bin";
import mlpWasm from "../wasm/mlp_infer.wasm";
import { createWasmMlpProgramFromModule, createWasmNnBackfill } from "../../backfill";
import { MatchRoom, parseSocketSeq, type RestoredSocketState, type RoomSocket } from "../../room";
import { createDoSimAdapter, HELM_AND_HULL_SIM_LAYOUT } from "./sim_layout";

export interface Env {
  readonly MATCH_ROOM: DurableObjectNamespace;
  readonly ALLOWED_ORIGINS?: string;
}

function isAllowedWsOrigin(request: Request, url: URL, allowedRaw?: string): boolean {
  const origin = request.headers.get("Origin");
  if (!origin) return true;
  if (allowedRaw && allowedRaw.trim().length > 0) {
    const allowed = allowedRaw.split(",").map((s) => s.trim()).filter((s) => s.length > 0);
    return allowed.includes(origin);
  }
  if (origin === url.origin) return true;
  try {
    const parsed = new URL(origin);
    return parsed.hostname === "localhost" || parsed.hostname === "127.0.0.1";
  } catch {
    return false;
  }
}

interface SocketAttachment {
  readonly id: string;
  readonly seq: number;
  readonly slot?: 0 | 1;
  readonly ready?: boolean;
  readonly epoch?: number;
  readonly seedHint?: number;
}

const TICK_HZ = 60;
const TICK_MS = 1000 / TICK_HZ;
const MAX_SUBSTEPS = 4;

function readAttachment(ws: CfWebSocket): SocketAttachment | null {
  const raw = ws.deserializeAttachment();
  if (typeof raw !== "object" || raw === null || !("id" in raw) || typeof raw.id !== "string") return null;
  const rawSeq = "seq" in raw && typeof raw.seq === "number" && Number.isInteger(raw.seq) && raw.seq >= 0 ? raw.seq : 0;
  const seq = Math.max(rawSeq, parseSocketSeq(raw.id));
  const slot = "slot" in raw && (raw.slot === 0 || raw.slot === 1) ? raw.slot : undefined;
  const ready = "ready" in raw && typeof raw.ready === "boolean" ? raw.ready : undefined;
  const epoch = "epoch" in raw && typeof raw.epoch === "number" && Number.isInteger(raw.epoch) && raw.epoch > 0 ? raw.epoch : undefined;
  const seedHint = "seedHint" in raw && typeof raw.seedHint === "number" ? (raw.seedHint >>> 0) : undefined;
  return {
    id: raw.id,
    seq,
    ...(slot !== undefined ? { slot } : {}),
    ...(ready !== undefined ? { ready } : {}),
    ...(epoch !== undefined ? { epoch } : {}),
    ...(seedHint !== undefined ? { seedHint } : {}),
  };
}

function attachmentStateKey(st: RestoredSocketState): string {
  return `${st.slot}:${st.ready ? 1 : 0}:${st.epoch}:${st.seedHint ?? 0}`;
}

function wrapSocket(id: string, ws: CfWebSocket): RoomSocket {
  return {
    id,
    send(data: ArrayBuffer | Uint8Array): void {
      ws.send(data);
    },
    close(code?: number, reason?: string): void {
      try {
        ws.close(code ?? 1000, reason ?? "room close");
      } catch {
        // Already closed.
      }
    },
  };
}

export class MatchRoomDO {
  private readonly ctx: DurableObjectState;
  private readonly room: MatchRoom;
  private readonly socketIds = new WeakMap<CfWebSocket, string>();
  private readonly persistedKeys = new WeakMap<CfWebSocket, string>();
  private nextSocketSeq = 0;
  private tickTimer: ReturnType<typeof setTimeout> | null = null;
  private nextTickAtMs = 0;

  constructor(ctx: DurableObjectState, _env: Env) {
    this.ctx = ctx;
    const sim = createDoSimAdapter(simWasm, HELM_AND_HULL_SIM_LAYOUT);
    const mlpProgram = createWasmMlpProgramFromModule(mlpWasm);
    const backfill = createWasmNnBackfill(mlpProgram, goalCaptainBin);
    this.room = new MatchRoom({ sim, backfill });
    let maxSeq = 0;
    for (const ws of ctx.getWebSockets()) {
      const att = readAttachment(ws);
      if (att === null) continue;
      if (att.seq > maxSeq) maxSeq = att.seq;
      this.socketIds.set(ws, att.id);
      if (att.slot !== undefined && att.ready !== undefined && att.epoch !== undefined) {
        const state: RestoredSocketState = {
          slot: att.slot, ready: att.ready, epoch: att.epoch,
          ...(att.seedHint !== undefined ? { seedHint: att.seedHint } : {}),
        };
        this.room.restoreSocket(wrapSocket(att.id, ws), state);
        this.persistedKeys.set(ws, attachmentStateKey(state));
      } else {
        this.room.onConnect(wrapSocket(att.id, ws));
      }
    }
    this.nextSocketSeq = maxSeq;
  }

  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname.endsWith("/stats")) {
      return Response.json(this.room.getStats(), {
        headers: { "cache-control": "no-store" },
      });
    }

    const upgrade = request.headers.get("Upgrade");
    if (!upgrade || upgrade.toLowerCase() !== "websocket") {
      return new Response("Expected WebSocket upgrade or /stats", { status: 426 });
    }

    const pair = new WebSocketPair();
    const client = pair[0];
    const server = pair[1];
    const seq = ++this.nextSocketSeq;
    const socketId = `ws-${seq}`;

    const conn = this.room.onConnect(wrapSocket(socketId, server));
    if (!conn.ok) {
      server.close(1013, conn.reason);
      return new Response(conn.reason, { status: 409 });
    }

    this.ctx.acceptWebSocket(server, [`slot-${conn.slot}`]);
    this.socketIds.set(server, socketId);
    this.syncSocketAttachment(server, socketId, seq);

    const init: CfResponseInit = { status: 101, webSocket: client };
    return new Response(null, init);
  }

  webSocketMessage(ws: CfWebSocket, message: string | ArrayBuffer): void {
    if (typeof message === "string") return;
    const id = this.resolveSocketId(ws);
    if (!id) return;

    this.room.onMessage(id, message);
    this.syncSocketAttachment(ws, id, parseSocketSeq(id));
    if (this.room.currentPhase === "Running" && this.tickTimer === null) {
      this.startTickLoop();
    }
  }

  webSocketClose(ws: CfWebSocket, code: number, reason: string, _wasClean: boolean): void {
    try {
      ws.close(code, reason);
    } catch {
      // Already closed.
    }
    this.handleDisconnect(ws);
  }

  webSocketError(ws: CfWebSocket, _error: unknown): void {
    this.handleDisconnect(ws);
  }

  private resolveSocketId(ws: CfWebSocket): string | null {
    const cached = this.socketIds.get(ws);
    if (cached !== undefined) return cached;
    const restored = readAttachment(ws);
    if (restored === null) return null;
    if (restored.seq > this.nextSocketSeq) this.nextSocketSeq = restored.seq;
    this.socketIds.set(ws, restored.id);
    return restored.id;
  }

  private syncSocketAttachment(ws: CfWebSocket, id: string, seq: number): void {
    const state = this.room.getSocketState(id);
    if (state === null) return;
    const key = attachmentStateKey(state);
    if (this.persistedKeys.get(ws) === key) return;
    const attachment: SocketAttachment = {
      id,
      seq,
      slot: state.slot,
      ready: state.ready,
      epoch: state.epoch,
      ...(state.seedHint !== undefined ? { seedHint: state.seedHint } : {}),
    };
    ws.serializeAttachment(attachment);
    this.persistedKeys.set(ws, key);
  }

  private handleDisconnect(ws: CfWebSocket): void {
    const id = this.resolveSocketId(ws);
    if (id !== null) {
      this.room.onDisconnect(id);
    }
    if (this.room.activeSocketCount === 0 || this.room.currentPhase !== "Running") {
      this.stopTickLoop();
    }
  }

  private startTickLoop(): void {
    this.stopTickLoop();
    this.nextTickAtMs = performance.now() + TICK_MS;
    this.scheduleNextTick();
  }

  private stopTickLoop(): void {
    if (this.tickTimer !== null) {
      clearTimeout(this.tickTimer);
      this.tickTimer = null;
    }
  }

  private scheduleNextTick(): void {
    if (this.room.currentPhase !== "Running" || this.room.activeSocketCount === 0) return;
    const delayMs = Math.max(1, Math.round(this.nextTickAtMs - performance.now()));
    this.tickTimer = setTimeout(() => {
      this.tickTimer = null;
      this.onTickWakeup();
    }, delayMs);
  }

  private onTickWakeup(): void {
    if (this.room.currentPhase !== "Running" || this.room.activeSocketCount === 0) {
      this.stopTickLoop();
      return;
    }

    const now = performance.now();
    let steps = 0;
    while (this.room.currentPhase === "Running" && now >= this.nextTickAtMs - 0.5 && steps < MAX_SUBSTEPS) {
      this.room.stepTick();
      this.nextTickAtMs += TICK_MS;
      steps += 1;
    }
    if (now - this.nextTickAtMs > TICK_MS * MAX_SUBSTEPS) {
      this.nextTickAtMs = now + TICK_MS;
    }
    if (this.room.currentPhase === "Running" && this.room.activeSocketCount > 0) {
      this.scheduleNextTick();
    } else {
      this.stopTickLoop();
    }
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname === "/health") {
      return Response.json(
        {
          ok: true,
          service: "hull-engine-do",
          layoutHash: HELM_AND_HULL_SIM_LAYOUT.layoutHash,
          buildHash: HELM_AND_HULL_SIM_LAYOUT.buildHash,
          storageWrites: 0,
        },
        { headers: { "cache-control": "no-store" } },
      );
    }

    const match = url.pathname.match(/^\/room\/([A-Za-z0-9_-]{1,64})(\/stats|\/ws)?$/);
    if (match && match[1]) {
      const upgrade = request.headers.get("Upgrade");
      if (upgrade && upgrade.toLowerCase() === "websocket" && !isAllowedWsOrigin(request, url, env.ALLOWED_ORIGINS)) {
        return new Response("Forbidden Origin", { status: 403 });
      }
      const stub = env.MATCH_ROOM.get(env.MATCH_ROOM.idFromName(match[1]));
      return stub.fetch(request);
    }
    return new Response("Not Found", { status: 404 });
  },
};
