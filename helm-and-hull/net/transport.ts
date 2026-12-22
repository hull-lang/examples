// BinaryTransport abstraction and leak-free WebSocket transport with explicit unsubscribes.

import { MSG_SNAPSHOT, MSG_WELCOME } from "./protocol";

export type Unsubscribe = () => void;

export interface BinaryTransport {
  send(data: ArrayBuffer | Uint8Array): void;
  close(code?: number, reason?: string): void;
  readonly readyState: number;
  onMessage(handler: (data: ArrayBuffer) => void): Unsubscribe | void;
  onOpen(handler: () => void): Unsubscribe | void;
  onClose(handler: (code: number, reason: string) => void): Unsubscribe | void;
  onError(handler: (err: unknown) => void): Unsubscribe | void;
}

function normalizeBinaryPayload(data: unknown): ArrayBuffer | null {
  if (data instanceof ArrayBuffer) return data;
  if (ArrayBuffer.isView(data)) {
    const out = new Uint8Array(data.byteLength);
    out.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    return out.buffer;
  }
  return null;
}

/**
 * Wraps a standard browser / Bun / Node WebSocket into a BinaryTransport with full
 * listener cleanup via unsubscribe functions on every subscription.
 */
export function createWebSocketTransport(
  url: string,
  opts?: {
    readonly receiveDelayRangeMs?: readonly [number, number];
    readonly delaySkipWelcome?: boolean;
  },
): BinaryTransport {
  const ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";

  let msgHandler: ((data: ArrayBuffer) => void) | null = null;
  let openHandler: (() => void) | null = null;
  let closeHandler: ((code: number, reason: string) => void) | null = null;
  let errorHandler: ((err: unknown) => void) | null = null;

  const pendingTimers = new Set<ReturnType<typeof setTimeout>>();
  const delayRange = opts?.receiveDelayRangeMs;
  const delaySkipWelcome = opts?.delaySkipWelcome ?? false;
  let lastDeliverAt = 0;

  const clearTimers = (): void => {
    for (const id of pendingTimers) clearTimeout(id);
    pendingTimers.clear();
  };

  const onWsOpen = (): void => { openHandler?.(); };
  const onWsClose = (ev: CloseEvent): void => { clearTimers(); closeHandler?.(ev.code, ev.reason); };
  const onWsError = (ev: Event): void => { errorHandler?.(ev); };
  const onWsMessage = (ev: MessageEvent): void => {
    const raw = normalizeBinaryPayload(ev.data);
    if (!raw || !msgHandler) return;
    const handler = msgHandler;

    if (!delayRange) {
      handler(raw);
      return;
    }
    const firstByte = raw.byteLength > 0 ? new Uint8Array(raw)[0] : 0;
    if (delaySkipWelcome && (firstByte === MSG_WELCOME || firstByte === MSG_SNAPSHOT)) {
      handler(raw);
      return;
    }
    const minMs = Math.max(0, delayRange[0]);
    const maxMs = Math.max(minMs, delayRange[1]);
    const now = performance.now();
    const deliverAt = Math.max(now + minMs + Math.random() * (maxMs - minMs), lastDeliverAt + 1);
    lastDeliverAt = deliverAt;
    const timer = setTimeout(() => {
      pendingTimers.delete(timer);
      if (msgHandler === handler) handler(raw);
    }, Math.max(0, deliverAt - now));
    pendingTimers.add(timer);
  };

  ws.addEventListener("open", onWsOpen);
  ws.addEventListener("close", onWsClose);
  ws.addEventListener("error", onWsError);
  ws.addEventListener("message", onWsMessage);

  return {
    get readyState(): number { return ws.readyState; },
    send(data: ArrayBuffer | Uint8Array): void {
      if (ws.readyState === WebSocket.OPEN) ws.send(data);
    },
    close(code?: number, reason?: string): void {
      clearTimers();
      ws.removeEventListener("open", onWsOpen);
      ws.removeEventListener("close", onWsClose);
      ws.removeEventListener("error", onWsError);
      ws.removeEventListener("message", onWsMessage);
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close(code ?? 1000, reason ?? "client close");
      }
    },
    onMessage(handler): Unsubscribe {
      msgHandler = handler;
      return () => { if (msgHandler === handler) msgHandler = null; };
    },
    onOpen(handler): Unsubscribe {
      openHandler = handler;
      if (ws.readyState === WebSocket.OPEN) handler();
      return () => { if (openHandler === handler) openHandler = null; };
    },
    onClose(handler): Unsubscribe {
      closeHandler = handler;
      return () => { if (closeHandler === handler) closeHandler = null; };
    },
    onError(handler): Unsubscribe {
      errorHandler = handler;
      return () => { if (errorHandler === handler) errorHandler = null; };
    },
  };
}
