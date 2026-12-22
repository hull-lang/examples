// Single source of truth for fixed-byte binary wire framing, wrap-safe quantization,
// wrap-safe 16-bit sequence ordering, and strict domain-validating decoders.

export const PROTOCOL_VERSION = 2 as const;
export const MSG_HELLO = 0x01 as const;
export const MSG_WELCOME = 0x02 as const;
export const MSG_INPUT = 0x03 as const;
export const MSG_TICK_FRAME = 0x04 as const;
export const MSG_PING = 0x05 as const;
export const MSG_PONG = 0x06 as const;
export const MSG_SNAPSHOT = 0x07 as const;

export const HELLO_BYTES = 24 as const;
export const WELCOME_BYTES = 28 as const;
export const INPUT_BYTES = 16 as const;
export const TICK_FRAME_BYTES = 32 as const;
export const PING_BYTES = 12 as const;
export const PONG_BYTES = 12 as const;
export const SNAPSHOT_HEADER_BYTES = 36 as const;

export const TICK_FLAG_DONE = 0x01 as const;
export const SLOT_AUTO = 0xff as const;
export const VALID_BUTTON_MASK = 0x0f as const;
export const MAX_SHIP_SLOTS = 2 as const;
export const MAX_RUDDER_ABS = 1.01 as const;

export interface RawInput { readonly rudder: number; readonly sailCmd: number; readonly aimYaw: number; readonly buttons: number; }
export interface QuantizedInput { readonly buttons: number; readonly sailCmd: number; readonly rudderI16: number; readonly aimYawU16: number; }
export interface HelloMessage { readonly type: typeof MSG_HELLO; readonly protoVer: number; readonly shipSlotHint: number; readonly flags: number; readonly seedHint: number; readonly layoutHash: string; readonly buildHash: string; }
export interface WelcomeMessage { readonly type: typeof MSG_WELCOME; readonly shipSlot: number; readonly shipCount: number; readonly seed: number; readonly serverTick: number; readonly layoutHash: string; readonly buildHash: string; }
export interface InputMessage { readonly type: typeof MSG_INPUT; readonly seq: number; readonly shipSlot: number; readonly tick: number; readonly buttons: number; readonly sailCmd: number; readonly rudderI16: number; readonly aimYawU16: number; }
export interface TickFrameMessage { readonly type: typeof MSG_TICK_FRAME; readonly flags: number; readonly tick: number; readonly slabHash: number; readonly p0: QuantizedInput; readonly p1: QuantizedInput; readonly outcome: number; }
export interface PingMessage { readonly type: typeof MSG_PING; readonly flags: number; readonly seq: number; readonly clientTimeUs: number; readonly serverTimeUs: number; }
export interface PongMessage { readonly type: typeof MSG_PONG; readonly flags: number; readonly seq: number; readonly clientTimeUs: number; readonly serverTimeUs: number; }
export interface SnapshotMessage { readonly type: typeof MSG_SNAPSHOT; readonly serverTick: number; readonly seed: number; readonly layoutHash: string; readonly buildHash: string; readonly slabHash: number; readonly slabBytes: Uint8Array; }
export type WireMessage = HelloMessage | WelcomeMessage | InputMessage | TickFrameMessage | PingMessage | PongMessage | SnapshotMessage;

export const NEUTRAL_INPUT: QuantizedInput = Object.freeze({ buttons: 0, sailCmd: 0, rudderI16: 0, aimYawU16: 0 });

const I16_SCALE = 32767;
const U16_FULL_TURN = 65536;
const PI = Math.PI;
const TAU = Math.PI * 2;

export function isSeqNewer(next: number, prev: number): boolean {
  const diff = (next - prev) & 0xffff;
  return diff > 0 && diff < 0x8000;
}

export function wrap0ToTau(rad: number): number {
  if (!Number.isFinite(rad)) return 0;
  const m = rad % TAU;
  return m < 0 ? m + TAU : m;
}

export function quantizeRudder(v: number): number {
  return !Number.isFinite(v) ? 0 : Math.round((v < -1 ? -1 : v > 1 ? 1 : v) * I16_SCALE) | 0;
}

export function dequantizeRudder(q: number): number {
  return Math.fround((q < -I16_SCALE ? -I16_SCALE : q > I16_SCALE ? I16_SCALE : q) / I16_SCALE);
}

/** Canonical wrap-safe u16 angle quantization modulo 2*PI (eliminates +-PI seam flips). */
export function quantizeAimYaw(rad: number): number {
  return !Number.isFinite(rad) ? 0 : Math.round((wrap0ToTau(rad) / TAU) * U16_FULL_TURN) & 0xffff;
}

export function dequantizeAimYaw(q: number): number {
  const rad = (((q >>> 0) & 0xffff) / U16_FULL_TURN) * TAU;
  return Math.fround(rad >= PI ? rad - TAU : rad);
}

export function quantizeSailCmd(cmd: number): number {
  return !Number.isFinite(cmd) || cmd === 0 ? 0 : cmd > 0 ? 1 : -1;
}

export function quantizeButtons(buttons: number): number {
  return (buttons >>> 0) & VALID_BUTTON_MASK;
}

export function validateRawInput(raw: RawInput): boolean {
  return (
    Number.isFinite(raw.rudder) && Math.abs(raw.rudder) <= MAX_RUDDER_ABS &&
    (raw.sailCmd === -1 || raw.sailCmd === 0 || raw.sailCmd === 1) &&
    Number.isFinite(raw.aimYaw) &&
    Number.isInteger(raw.buttons) && raw.buttons >= 0 && raw.buttons <= VALID_BUTTON_MASK
  );
}

export function quantizeInput(raw: RawInput): QuantizedInput {
  return {
    buttons: quantizeButtons(raw.buttons),
    sailCmd: quantizeSailCmd(raw.sailCmd),
    rudderI16: quantizeRudder(raw.rudder),
    aimYawU16: quantizeAimYaw(raw.aimYaw),
  };
}

export function quantizeInputStrict(raw: RawInput): QuantizedInput | null {
  return validateRawInput(raw) ? quantizeInput(raw) : null;
}

export function inputsEqual(a: QuantizedInput, b: QuantizedInput): boolean {
  return a.buttons === b.buttons && a.sailCmd === b.sailCmd && a.rudderI16 === b.rudderI16 && a.aimYawU16 === b.aimYawU16;
}

export function splitHash64(hex: string): { readonly lo: number; readonly hi: number } {
  const clean = hex.trim().toLowerCase().padStart(16, "0").slice(-16);
  return { lo: Number.parseInt(clean.slice(8, 16), 16) >>> 0, hi: Number.parseInt(clean.slice(0, 8), 16) >>> 0 };
}

export function joinHash64(lo: number, hi: number): string {
  return (hi >>> 0).toString(16).padStart(8, "0") + (lo >>> 0).toString(16).padStart(8, "0");
}

function isValidSlot(slot: number): boolean { return slot === 0 || slot === 1; }

function isValidQuantized(q: QuantizedInput): boolean {
  return (
    (q.buttons & ~VALID_BUTTON_MASK) === 0 &&
    (q.sailCmd === -1 || q.sailCmd === 0 || q.sailCmd === 1) &&
    q.rudderI16 >= -I16_SCALE && q.rudderI16 <= I16_SCALE &&
    q.aimYawU16 >= 0 && q.aimYawU16 <= 0xffff
  );
}

function writeHashPair(v: DataView, off: number, layoutHash: string, buildHash: string): void {
  const lh = splitHash64(layoutHash);
  const bh = splitHash64(buildHash);
  v.setUint32(off, lh.lo, true); v.setUint32(off + 4, lh.hi, true);
  v.setUint32(off + 8, bh.lo, true); v.setUint32(off + 12, bh.hi, true);
}

function writeQ6(v: DataView, off: number, q: QuantizedInput): void {
  v.setUint8(off, q.buttons & 0xff); v.setInt8(off + 1, q.sailCmd | 0);
  v.setInt16(off + 2, q.rudderI16 | 0, true); v.setUint16(off + 4, q.aimYawU16 & 0xffff, true);
}

function readQ6(v: DataView, off: number): QuantizedInput {
  return { buttons: v.getUint8(off), sailCmd: v.getInt8(off + 1), rudderI16: v.getInt16(off + 2, true), aimYawU16: v.getUint16(off + 4, true) };
}

function encodeFixed(size: number, write: (v: DataView) => void): ArrayBuffer {
  const buf = new ArrayBuffer(size);
  write(new DataView(buf));
  return buf;
}

export function writeHelloInto(v: DataView, m: Omit<HelloMessage, "type">): void {
  v.setUint8(0, MSG_HELLO); v.setUint8(1, m.protoVer & 0xff);
  v.setUint8(2, m.shipSlotHint & 0xff); v.setUint8(3, m.flags & 0xff);
  v.setUint32(4, m.seedHint >>> 0, true);
  writeHashPair(v, 8, m.layoutHash, m.buildHash);
}
export const encodeHello = (m: Omit<HelloMessage, "type">): ArrayBuffer => encodeFixed(HELLO_BYTES, (v) => writeHelloInto(v, m));

export function writeWelcomeInto(v: DataView, m: Omit<WelcomeMessage, "type">): void {
  v.setUint8(0, MSG_WELCOME); v.setUint8(1, m.shipSlot & 0xff);
  v.setUint8(2, m.shipCount & 0xff); v.setUint8(3, 0);
  v.setUint32(4, m.seed >>> 0, true); v.setUint32(8, m.serverTick >>> 0, true);
  writeHashPair(v, 12, m.layoutHash, m.buildHash);
}
export const encodeWelcome = (m: Omit<WelcomeMessage, "type">): ArrayBuffer => encodeFixed(WELCOME_BYTES, (v) => writeWelcomeInto(v, m));

export function writeInputInto(v: DataView, m: Omit<InputMessage, "type">): void {
  v.setUint8(0, MSG_INPUT); v.setUint8(1, m.shipSlot & 0xff);
  v.setUint16(2, m.seq & 0xffff, true); v.setUint32(4, m.tick >>> 0, true);
  v.setInt16(8, m.rudderI16 | 0, true); v.setUint16(10, m.aimYawU16 & 0xffff, true);
  v.setInt8(12, m.sailCmd | 0); v.setUint8(13, m.buttons & 0xff); v.setUint16(14, 0, true);
}
export const encodeInput = (m: Omit<InputMessage, "type">): ArrayBuffer => encodeFixed(INPUT_BYTES, (v) => writeInputInto(v, m));

export function writeTickFrameInto(v: DataView, m: Omit<TickFrameMessage, "type">): void {
  v.setUint8(0, MSG_TICK_FRAME); v.setUint8(1, m.flags & 0xff);
  v.setUint8(2, m.outcome & 0xff); v.setUint8(3, 0);
  v.setUint32(4, m.tick >>> 0, true); v.setUint32(8, m.slabHash >>> 0, true);
  writeQ6(v, 12, m.p0); writeQ6(v, 18, m.p1);
  v.setUint32(24, 0, true); v.setUint32(28, 0, true);
}
export const encodeTickFrame = (m: Omit<TickFrameMessage, "type">): ArrayBuffer => encodeFixed(TICK_FRAME_BYTES, (v) => writeTickFrameInto(v, m));

function writeTiming(v: DataView, op: typeof MSG_PING | typeof MSG_PONG, m: Omit<PingMessage, "type">): void {
  v.setUint8(0, op); v.setUint8(1, m.flags & 0xff); v.setUint16(2, m.seq & 0xffff, true);
  v.setUint32(4, m.clientTimeUs >>> 0, true); v.setUint32(8, m.serverTimeUs >>> 0, true);
}
export const writePingInto = (v: DataView, m: Omit<PingMessage, "type">): void => writeTiming(v, MSG_PING, m);
export const encodePing = (m: Omit<PingMessage, "type">): ArrayBuffer => encodeFixed(PING_BYTES, (v) => writePingInto(v, m));
export const writePongInto = (v: DataView, m: Omit<PongMessage, "type">): void => writeTiming(v, MSG_PONG, m);
export const encodePong = (m: Omit<PongMessage, "type">): ArrayBuffer => encodeFixed(PONG_BYTES, (v) => writePongInto(v, m));

export function encodeSnapshot(m: Omit<SnapshotMessage, "type">): ArrayBuffer {
  const len = m.slabBytes.byteLength >>> 0;
  const buf = new ArrayBuffer(SNAPSHOT_HEADER_BYTES + len);
  const v = new DataView(buf);
  v.setUint8(0, MSG_SNAPSHOT); v.setUint8(1, 0); v.setUint16(2, 0, true);
  v.setUint32(4, m.serverTick >>> 0, true); v.setUint32(8, m.seed >>> 0, true);
  writeHashPair(v, 12, m.layoutHash, m.buildHash);
  v.setUint32(28, m.slabHash >>> 0, true); v.setUint32(32, len, true);
  new Uint8Array(buf, SNAPSHOT_HEADER_BYTES, len).set(m.slabBytes);
  return buf;
}

export function toDataView(data: ArrayBuffer | ArrayBufferView): DataView {
  return data instanceof ArrayBuffer ? new DataView(data) : new DataView(data.buffer, data.byteOffset, data.byteLength);
}

export function decodeHello(data: ArrayBuffer | ArrayBufferView): HelloMessage | null {
  const v = toDataView(data);
  if (v.byteLength !== HELLO_BYTES || v.getUint8(0) !== MSG_HELLO) return null;
  const shipSlotHint = v.getUint8(2);
  if (!isValidSlot(shipSlotHint) && shipSlotHint !== SLOT_AUTO) return null;
  return {
    type: MSG_HELLO, protoVer: v.getUint8(1), shipSlotHint, flags: v.getUint8(3), seedHint: v.getUint32(4, true),
    layoutHash: joinHash64(v.getUint32(8, true), v.getUint32(12, true)),
    buildHash: joinHash64(v.getUint32(16, true), v.getUint32(20, true)),
  };
}

export function decodeWelcome(data: ArrayBuffer | ArrayBufferView): WelcomeMessage | null {
  const v = toDataView(data);
  if (v.byteLength !== WELCOME_BYTES || v.getUint8(0) !== MSG_WELCOME) return null;
  const shipSlot = v.getUint8(1);
  const shipCount = v.getUint8(2);
  if (!isValidSlot(shipSlot) || shipCount < 2 || shipCount > 32) return null;
  return {
    type: MSG_WELCOME, shipSlot, shipCount, seed: v.getUint32(4, true), serverTick: v.getUint32(8, true),
    layoutHash: joinHash64(v.getUint32(12, true), v.getUint32(16, true)),
    buildHash: joinHash64(v.getUint32(20, true), v.getUint32(24, true)),
  };
}

export function decodeClientInput(data: ArrayBuffer | ArrayBufferView): InputMessage | null {
  const v = toDataView(data);
  if (v.byteLength !== INPUT_BYTES || v.getUint8(0) !== MSG_INPUT) return null;
  const shipSlot = v.getUint8(1);
  const q: QuantizedInput = { rudderI16: v.getInt16(8, true), aimYawU16: v.getUint16(10, true), sailCmd: v.getInt8(12), buttons: v.getUint8(13) };
  if (!isValidSlot(shipSlot) || v.getUint16(14, true) !== 0 || !isValidQuantized(q)) return null;
  return { type: MSG_INPUT, seq: v.getUint16(2, true), shipSlot, tick: v.getUint32(4, true), ...q };
}

export function decodeServerTick(data: ArrayBuffer | ArrayBufferView): TickFrameMessage | null {
  const v = toDataView(data);
  if (v.byteLength !== TICK_FRAME_BYTES || v.getUint8(0) !== MSG_TICK_FRAME) return null;
  const flags = v.getUint8(1);
  if ((flags & ~TICK_FLAG_DONE) !== 0) return null;
  const p0 = readQ6(v, 12);
  const p1 = readQ6(v, 18);
  if (!isValidQuantized(p0) || !isValidQuantized(p1)) return null;
  return { type: MSG_TICK_FRAME, flags, outcome: v.getUint8(2), tick: v.getUint32(4, true), slabHash: v.getUint32(8, true), p0, p1 };
}

export function decodeSnapshot(data: ArrayBuffer | ArrayBufferView): SnapshotMessage | null {
  const v = toDataView(data);
  if (v.byteLength < SNAPSHOT_HEADER_BYTES || v.getUint8(0) !== MSG_SNAPSHOT) return null;
  const slabLen = v.getUint32(32, true);
  if (slabLen === 0 || v.byteLength !== SNAPSHOT_HEADER_BYTES + slabLen) return null;
  const slabBytes = new Uint8Array(slabLen);
  slabBytes.set(new Uint8Array(v.buffer, v.byteOffset + SNAPSHOT_HEADER_BYTES, slabLen));
  return {
    type: MSG_SNAPSHOT, serverTick: v.getUint32(4, true), seed: v.getUint32(8, true),
    layoutHash: joinHash64(v.getUint32(12, true), v.getUint32(16, true)),
    buildHash: joinHash64(v.getUint32(20, true), v.getUint32(24, true)),
    slabHash: v.getUint32(28, true), slabBytes,
  };
}

export function decodeMessage(data: ArrayBuffer | ArrayBufferView): WireMessage | null {
  const v = toDataView(data);
  if (v.byteLength < 1) return null;
  const op = v.getUint8(0);
  if (op === MSG_HELLO) return decodeHello(v);
  if (op === MSG_WELCOME) return decodeWelcome(v);
  if (op === MSG_INPUT) return decodeClientInput(v);
  if (op === MSG_TICK_FRAME) return decodeServerTick(v);
  if (op === MSG_SNAPSHOT) return decodeSnapshot(v);
  if ((op === MSG_PING || op === MSG_PONG) && v.byteLength === PING_BYTES) {
    return { type: op, flags: v.getUint8(1), seq: v.getUint16(2, true), clientTimeUs: v.getUint32(4, true), serverTimeUs: v.getUint32(8, true) };
  }
  return null;
}
