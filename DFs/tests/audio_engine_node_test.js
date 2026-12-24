// Node test for ui/audio_engine.js (fake Web Audio): the HUD sound plays for uploads and the live scanner, nothing else.
const fs = require("fs"), path = require("path"), assert = require("assert");
const src = fs.readFileSync(path.join(__dirname, "..", "ui", "audio_engine.js"), "utf8");
const make = new Function(src + "\nreturn __dfdMakeEngine;")();

function fakeWin() {
  const started = [], stopped = [], timers = [];
  const param = (v) => ({value: v, cancelScheduledValues() {}, setValueAtTime() {}, exponentialRampToValueAtTime() {}, setTargetAtTime() {}});
  const node = () => ({connect() {}, gain: param(1), threshold: param(0), knee: param(0), ratio: param(0), attack: param(0), release: param(0)});
  class Ctx {
    constructor() { this.currentTime = 0; this.state = "running"; this.destination = {}; }
    createGain() { return node(); }
    createDynamicsCompressor() { return node(); }
    createBufferSource() { const s = {buffer: null, loop: false, connect() {}, start() { started.push(s); }, stop() { stopped.push(s); }}; return s; }
    decodeAudioData(ab, ok) { ok({duration: 17, length: ab.byteLength}); return Promise.resolve(); }
    resume() { return Promise.resolve(); }
  }
  const win = {AudioContext: Ctx, atob: (b) => Buffer.from(b, "base64").toString("binary"), console, document: {addEventListener() {}, createElement: () => ({style: {}, remove() {}}), body: {appendChild() {}}},
    setTimeout: (f, ms) => { timers.push({f, ms}); return timers.length; }, clearTimeout() {}, setInterval: () => 1, clearInterval() {}};
  return {win, started, stopped, timers};
}
const tick = () => new Promise((r) => setImmediate(r));
const DATA = Buffer.from("fake-mp3-bytes").toString("base64");

(async () => {
  let n = 0; const ok = (c, m) => { assert.ok(c, m); n++; };

  // upload: scan_start -> looping sound; verdict -> stops; scan_stop -> stops
  let t = fakeWin(), e = make(t.win);
  e.exec({ev: "preload", cfg: {enabled: true, vol: 1, data: DATA, pack: "x"}}); await tick();
  ok(e._state().decoded, "decoded after preload");
  e.exec({ev: "scan_start", cfg: {enabled: true, vol: 1}}); await tick();
  ok(t.started.length === 1 && t.started[0].loop === true, "scan_start plays the sound, looping");
  e.exec({ev: "progress", value: 0.5}); e.exec({ev: "stage"}); await tick();
  ok(t.started.length === 1, "progress / stage do not start extra sounds");
  e.exec({ev: "fake"}); ok(e._state().loop === false && t.stopped.length === 1, "verdict stops the sound");
  e.exec({ev: "scan_start"}); await tick(); e.exec({ev: "scan_stop"}); ok(t.stopped.length === 2, "scan_stop stops it");

  // disabled: nothing plays, scan_stop still honoured
  t = fakeWin(); e = make(t.win);
  e.exec({ev: "scan_start", cfg: {enabled: false, vol: 1, data: DATA}}); await tick();
  ok(t.started.length === 0, "disabled -> silent");

  // live: first live_tick starts the sound, repeated ticks do not restart it, live_stop / mute stop it
  t = fakeWin(); e = make(t.win);
  e.exec({ev: "preload", cfg: {enabled: true, vol: 1, data: DATA}}); await tick();
  e.exec({ev: "live_tick", value: {verdict: "real", n_faces: 0}}); await tick();
  e.exec({ev: "live_tick", value: {verdict: "real", n_faces: 1}}); e.exec({ev: "live_tick", value: {verdict: "fake", n_faces: 2}}); await tick();
  ok(t.started.length === 1, "live: one looping sound, even with no face in view");
  e.exec({ev: "live_mute", value: true}); ok(t.stopped.length === 1, "live mute stops it");
  e.exec({ev: "live_tick", value: {n_faces: 1}}); await tick(); ok(t.started.length === 1, "stays muted");
  e.exec({ev: "live_mute", value: false}); e.exec({ev: "live_tick", value: {n_faces: 1}}); await tick();
  ok(t.started.length === 2, "unmute -> plays again");
  e.exec({ev: "live_stop"}); ok(t.stopped.length === 2, "live_stop stops it");

  // test button: plays once (no loop)
  t = fakeWin(); e = make(t.win);
  e.exec({ev: "test", cfg: {enabled: true, vol: 1, data: DATA}}); await tick();
  ok(t.started.length === 1 && t.started[0].loop === false, "test plays the sound once");
  console.log("audio engine: " + n + " checks passed");
})().catch((err) => { console.error(err); process.exit(1); });
