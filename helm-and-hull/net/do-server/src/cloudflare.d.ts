// Minimal strict Cloudflare Workers + Durable Objects WebSocket Hibernation declarations
// plus compiled WebAssembly & binary asset import typing (zero external npm dependencies).

declare module "*.wasm" {
  const wasmModule: WebAssembly.Module;
  export default wasmModule;
}

declare module "*.bin" {
  const binaryData: ArrayBuffer;
  export default binaryData;
}

interface CfWebSocket {
  accept(): void;
  send(message: string | ArrayBuffer | ArrayBufferView): void;
  close(code?: number, reason?: string): void;
  serializeAttachment(value: unknown): void;
  deserializeAttachment(): unknown;
  readonly readyState: number;
}

declare class WebSocketPair {
  0: CfWebSocket;
  1: CfWebSocket;
}

interface CfResponseInit extends ResponseInit {
  readonly webSocket?: CfWebSocket;
}

interface DurableObjectId {
  toString(): string;
}

interface DurableObjectStub {
  fetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response>;
}

interface DurableObjectNamespace {
  idFromName(name: string): DurableObjectId;
  get(id: DurableObjectId): DurableObjectStub;
}

interface DurableObjectState {
  readonly id: DurableObjectId;
  acceptWebSocket(ws: CfWebSocket, tags?: readonly string[]): void;
  getWebSockets(tag?: string): CfWebSocket[];
  waitUntil(promise: Promise<unknown>): void;
}
