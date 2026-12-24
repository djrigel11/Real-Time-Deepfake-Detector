/* Deepfake Detector - analysis sound engine (v6): plays ONE sound, the user's HUD sound (static/sounds/hud_sound.mp3).
 *
 * Installed ONCE on the parent Streamlit page (as a <script> in the parent realm, so it survives the tiny component
 * iframes Streamlit creates and destroys on every rerun).  ui/sounds.py sends it commands:
 *
 *     engine.exec({ev: "scan_start" | "scan_stop" | "progress" | "tick" | "stage" | "lock" | "test" |
 *                      "real" | "fake" | "ai_generated" | "inconclusive" | "unclear" |
 *                      "live_tick" | "live_mute" | "live_stop" | "preload" | "setup",
 *                  value: <number|object>, cfg: {enabled, vol, data: <base64 mp3>, pack}})
 *
 * - Upload (image / video): scan_start starts the sound (looping); it fades out when the verdict arrives or the scan stops.
 * - Live scanner: the same sound loops while the scanner is running (live_tick), and stops with live_stop / the SOUND button.
 * - Loudness: the file is played unfiltered and boosted (about +7 dB at full volume) through a limiter, so it is loud and
 *   clear without clipping. The sidebar volume slider scales it.
 * No other sounds exist: there are no synthesised backup tones. If the file cannot be decoded a visible notice appears.
 */
function __dfdMakeEngine(P) {
  var VERSION = 6;
  var BOOST = 2.2;                                                 // about +7 dB over the file's own level at slider = 1.0
  var S = {enabled: true, vol: 1.0, data: "", pack: ""};
  var notified = false;
  var ctx = null, master = null, lim = null;
  var buffer = null, loading = null, failed = false;
  var loop = null, wd = null, testTimer = null;
  var live = {on: false, last: 0, muted: false, timer: null};
  var VERDICTS = {real: 1, fake: 1, ai_generated: 1, inconclusive: 1, unclear: 1};

  function clamp(v, lo, hi) { v = +v; if (!isFinite(v)) v = 0; return Math.max(lo == null ? 0 : lo, Math.min(hi == null ? 1 : hi, v)); }
  function now() { return ctx ? ctx.currentTime : 0; }
  function level() { return S.enabled ? clamp(S.vol) * BOOST : 0; }

  // ------------------------------------------------------------------ context
  function resumeCtx() { if (ctx && ctx.state !== "running") { try { var p = ctx.resume(); if (p && p.catch) p.catch(function () {}); } catch (e) {} } }

  function ensure() {
    var C = P.AudioContext || P.webkitAudioContext;
    if (!C) return null;
    if (!ctx) {
      try { ctx = new C(); } catch (e) { ctx = null; return null; }
      master = ctx.createGain();
      lim = ctx.createDynamicsCompressor();                        // brick-wall style limiter: loud, but never clipping
      lim.threshold.value = -3; lim.knee.value = 0; lim.ratio.value = 20; lim.attack.value = 0.002; lim.release.value = 0.12;
      master.connect(lim); lim.connect(ctx.destination);
      ["pointerdown", "keydown", "touchstart"].forEach(function (ev) { try { P.document.addEventListener(ev, resumeCtx, true); } catch (e) {} });
    }
    master.gain.value = level();
    resumeCtx();
    return ctx;
  }

  // ------------------------------------------------------------------ file
  function b64ToBuf(b64) {
    var bin = P.atob(b64), n = bin.length, u = new Uint8Array(n);
    for (var i = 0; i < n; i++) u[i] = bin.charCodeAt(i);
    return u.buffer;
  }

  function warn(msg) {                                             // one small, visible notice instead of a silent failure
    try { P.console && P.console.warn("[dfd-audio]", msg); } catch (e) {}
    if (notified) return;
    notified = true;
    try {
      var d = P.document.createElement("div");
      d.textContent = msg;
      d.style.cssText = "position:fixed;left:12px;bottom:12px;z-index:99999;background:#2a1a00;color:#ffc247;border:1px solid #ffc247;border-radius:8px;padding:8px 12px;font:13px sans-serif;max-width:340px";
      P.document.body.appendChild(d);
      P.setTimeout(function () { try { d.remove(); } catch (e) {} }, 9000);
    } catch (e) {}
  }

  function load() {
    if (buffer) return Promise.resolve(buffer);
    if (failed || !S.data) return Promise.resolve(null);
    if (loading) return loading;
    if (!ensure()) { failed = true; return Promise.resolve(null); }
    loading = new Promise(function (res, rej) {
      var p = ctx.decodeAudioData(b64ToBuf(S.data), res, rej);
      if (p && p.catch) p.catch(rej);
    }).then(function (b) { buffer = b; loading = null; return b; })
      .catch(function () { failed = true; loading = null; warn("The HUD sound (static/sounds/hud_sound.mp3) could not be decoded."); return null; });
    return loading;
  }

  // ------------------------------------------------------------------ the sound
  function armWatchdog() {
    if (wd) P.clearTimeout(wd);
    wd = P.setTimeout(function () { stopLoop(1.0); }, 240000);     // upload analysis never plays forever (refreshed by every progress update)
  }

  function stopLoop(fade) {
    if (wd) { P.clearTimeout(wd); wd = null; }
    if (testTimer) { P.clearTimeout(testTimer); testTimer = null; }
    if (!loop) return;
    var L = loop; loop = null;
    fade = fade == null ? 0.35 : fade;
    try {
      var t = now();
      L.gain.gain.cancelScheduledValues(t);
      L.gain.gain.setValueAtTime(Math.max(L.gain.gain.value, 0.0001), t);
      L.gain.gain.exponentialRampToValueAtTime(0.0001, t + fade);
      if (L.src) L.src.stop(t + fade + 0.05);
    } catch (e) {}
  }

  function startLoop(o) {
    o = o || {};
    if (!S.enabled || !ensure()) return;
    stopLoop(0.05);
    var g = ctx.createGain();
    g.gain.value = 1;
    g.connect(master);
    var L = {gain: g, src: null, live: !!o.live};
    loop = L;
    load().then(function (buf) {
      if (loop !== L) return;                                      // stopped / replaced while the file was decoding
      if (!buf) return;
      var s = ctx.createBufferSource();
      s.buffer = buf; s.loop = o.loop !== false; s.connect(g); s.start(0);
      L.src = s;
    });
    if (!o.live) armWatchdog();
  }

  function keepAlive() { if (loop && !loop.live) armWatchdog(); }

  // ------------------------------------------------------------------ live scanner
  function liveStop() {
    if (live.timer) { P.clearInterval(live.timer); live.timer = null; }
    if (live.on && loop && loop.live) stopLoop(0.6);
    live.on = false;
  }

  function liveTick(s) {
    if (!S.enabled || live.muted || !s) { if (live.on) liveStop(); return; }
    live.last = Date.now();
    if (!live.on) { live.on = true; startLoop({live: true}); }
    if (!live.timer) live.timer = P.setInterval(function () { if (Date.now() - live.last > 3000) liveStop(); }, 1000);
  }

  // ------------------------------------------------------------------ command entry point
  function applyCfg(c) {
    if (!c) return;
    if (typeof c.enabled === "boolean") S.enabled = c.enabled;
    if (c.vol != null) S.vol = clamp(c.vol);
    if (typeof c.data === "string" && c.data && c.data !== S.data) { S.data = c.data; S.pack = c.pack || ""; buffer = null; loading = null; failed = false; }
    if (ctx && master) master.gain.value = level();
    if (!S.enabled) { stopLoop(0.1); liveStop(); }
  }

  function exec(cmd) {
    try {
      if (!cmd) return;
      applyCfg(cmd.cfg);
      var ev = cmd.ev, v = cmd.value;
      if (ev === "setup") return;
      if (ev === "scan_stop") return stopLoop(0.35);               // always honoured, even when sounds are disabled
      if (ev === "live_mute") { live.muted = !!v; if (live.muted) liveStop(); return; }
      if (ev === "live_stop") return liveStop();
      if (!S.enabled) return;
      if (!ensure()) return;
      if (ev === "preload") { load(); return; }
      if (ev === "scan_start") return startLoop({});
      if (ev === "progress" || ev === "stage" || ev === "tick" || ev === "lock") return keepAlive();
      if (ev === "live_tick") return liveTick(v);
      if (ev === "test") { startLoop({loop: false}); testTimer = P.setTimeout(function () { stopLoop(0.8); }, 5000); return; }
      if (VERDICTS[ev]) return stopLoop(1.2);                      // verdict ready: the sound fades out
    } catch (e) {
      try { P.console && P.console.warn("[dfd-audio]", e); } catch (x) {}
    }
  }

  return {v: VERSION, exec: exec, _state: function () { return {S: {enabled: S.enabled, vol: S.vol, pack: S.pack}, loop: !!loop, live: live, decoded: !!buffer, failed: failed}; }};
}
