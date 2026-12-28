import assert from "node:assert/strict";

// Record Web Audio scheduling in the production host. No speaker or audio
// hardware is needed. Oscillators carry the chime, noise carries impacts.
export function audioProbe(seconds) {
  const hits = [];
  const param = {
    setValueAtTime() {}, setTargetAtTime() {}, linearRampToValueAtTime() {}, exponentialRampToValueAtTime() {},
  };
  const node = { connect(next) { return next; } };
  class AudioContext {
    destination = node;
    state = "running";
    sampleRate = 48000;
    get currentTime() { return seconds(); }
    createGain() { return { ...node, gain: { ...param } }; }
    createBuffer(_, size) { return { getChannelData: () => new Float32Array(size) }; }
    createBiquadFilter() { return { ...node, frequency: param }; }
    createOscillator() { return { ...node, frequency: param, start() {}, stop() {} }; }
    createBufferSource() {
      let start = 0;
      return {
        ...node,
        start(at) { start = at; },
        stop(end) { hits.push({ start, duration: Math.round(1000 * (end - start)) }); },
      };
    }
    async close() { this.state = "closed"; }
  }
  function check() {
    const strikes = hits.filter(({ duration }) => duration === 160);
    const splashes = hits.filter(({ duration }) => duration === 420);
    assert.equal(hits.length, strikes.length + splashes.length);
    assert(strikes.length && splashes.length, "Missing sound from the collapse");
    for (const [noise, gap] of [[strikes, 0.12], [splashes, 0.4]]) {
      for (let i = 1; i < noise.length; i++) assert(noise[i].start >= noise[i - 1].start + gap);
    }
    console.log("16× scheduled audio", { strikes: strikes.length, splashes: splashes.length });
  }
  return { AudioContext, check };
}
