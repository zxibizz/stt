/*
 * stt live dictation client — text appears in the input while you speak.
 *
 *   <script src="https://stt.priv.bubas.cc/dictate.js"></script>
 *   const d = SttDictation.attach(textarea, { button: micButton });  // click toggles
 *
 * Lower level:
 *   const s = new SttDictation({ onText(text, { final }) { ... } });
 *   await s.start();  ...  const text = await s.stop();
 *
 * Options: url (default: origin of this script), token (if the server has API keys),
 * onText(fullText, {final}), onState(state: idle|starting|listening|finishing), onError(err).
 * The server sends `partial` (live) and `final` (re-decoded on a pause) events per phrase;
 * onText always receives the whole text so far.
 */
(function (global) {
  "use strict";
  const script = document.currentScript;
  const DEFAULT_URL = script && script.src ? new URL(script.src).origin : location.origin;

  // Mic -> 16 kHz PCM16 in 100 ms packets (box-filter decimation from the device rate).
  const WORKLET = `
class SttPcm16 extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000; this.t = 0; this.acc = 0; this.cnt = 0;
    this.out = new Int16Array(1600); this.n = 0;
    this.port.onmessage = () => this.flush();
  }
  flush() {
    if (this.n) this.port.postMessage(this.out.slice(0, this.n).buffer);
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.acc += ch[i]; this.cnt++; this.t += 1;
      if (this.t >= this.ratio) {
        this.t -= this.ratio;
        let s = this.acc / this.cnt; this.acc = 0; this.cnt = 0;
        s = s < -1 ? -1 : s > 1 ? 1 : s;
        this.out[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        if (this.n === this.out.length) {
          this.port.postMessage(this.out.buffer, [this.out.buffer]);
          this.out = new Int16Array(1600); this.n = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("stt-pcm16", SttPcm16);`;

  function wsUrl(base, token) {
    const u = new URL("/v1/stream", base);
    u.protocol = u.protocol === "http:" ? "ws:" : "wss:";
    u.searchParams.set("sample_rate", "16000");
    if (token) u.searchParams.set("token", token);
    return u.toString();
  }

  class SttDictation {
    constructor(opts = {}) {
      this.url = opts.url || DEFAULT_URL;
      this.token = opts.token || null;
      this.onText = opts.onText || null;
      this.onState = opts.onState || null;
      this.onError = opts.onError || null;
      this.state = "idle";
      this.segments = [];
      this.pending = new Set();
      this._gen = 0;
      this._stopWaiters = [];
    }

    get text() {
      return this.segments.filter(Boolean).join(" ");
    }

    _set(state) {
      this.state = state;
      if (this.onState) this.onState(state);
    }

    _fail(err) {
      const e = err instanceof Error ? err : new Error(String(err));
      if (this.onError) this.onError(e);
      else console.error("stt:", e);
    }

    _message(ev) {
      let m;
      try { m = JSON.parse(ev.data); } catch { return; }
      if (m.type === "partial" || m.type === "final") {
        this.segments[m.segment] = m.text;
        if (m.type === "partial") this.pending.add(m.segment);
        else this.pending.delete(m.segment);
        if (this.onText) this.onText(this.text, { final: this.pending.size === 0 });
      } else if (m.type === "done") {
        this._gotDone = true;
        if (this._done) this._done();
      } else if (m.type === "error") {
        this._serverError = new Error(m.message || "stt error");
        if (this.state !== "starting") this._fail(this._serverError);
      }
    }

    _finished() {
      this._cleanup();
      this._set("idle");
      this.pending.clear();
      if (this.onText) this.onText(this.text, { final: true });
      const waiters = this._stopWaiters || [];
      this._stopWaiters = [];
      waiters.forEach((resolve) => resolve(this.text));
      return this.text;
    }

    async start() {
      if (this.state !== "idle") return;
      const gen = ++this._gen;
      const alive = () => {
        if (gen !== this._gen) throw new Error("cancelled");
      };
      this._set("starting");
      this._stopRequested = false;
      this._gotDone = false;
      this._serverError = null;
      this.segments = [];
      this.pending.clear();
      try {
        const media = await navigator.mediaDevices.getUserMedia({
          audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        });
        this.media = media;
        alive();
        const Ctx = global.AudioContext || global.webkitAudioContext;
        const ctx = (this.ctx = new Ctx());
        const blob = URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" }));
        try { await ctx.audioWorklet.addModule(blob); } finally { URL.revokeObjectURL(blob); }
        alive();
        const ws = (this.ws = new WebSocket(wsUrl(this.url, this.token)));
        ws.binaryType = "arraybuffer";
        await new Promise((resolve, reject) => {
          ws.onopen = resolve;
          ws.onerror = () => reject(new Error("cannot connect to " + this.url));
          ws.onclose = (e) => reject(new Error("connection closed: " + (e.reason || e.code)));
        });
        alive();
        ws.onmessage = (ev) => this._message(ev);
        ws.onerror = null;
        ws.onclose = (e) => {
          if (this._done) return this._done(); // stop() is waiting: it finishes
          if (gen !== this._gen || this.state === "idle") return;
          if (this._gotDone) return this._finished(); // server finished (long silence)
          this._gen++; // abort a start() still in progress
          const reported = this._serverError && this.state !== "starting";
          this._finished();
          if (!reported) this._fail(this._serverError || new Error("connection lost: " + (e.reason || e.code)));
        };
        this.source = ctx.createMediaStreamSource(media);
        this.node = new AudioWorkletNode(ctx, "stt-pcm16");
        this.node.port.onmessage = (e) => { if (ws.readyState === 1) ws.send(e.data); };
        this.source.connect(this.node);
        this.node.connect(ctx.destination); // outputs silence; keeps the node pulled
        if (ctx.state === "suspended") await ctx.resume();
        alive();
        this._set("listening");
        if (this._stopRequested) this.stop();
      } catch (err) {
        if (gen !== this._gen) return; // cancelled, or already reported by onclose
        this._gen++;
        this._finished();
        this._fail(err);
        throw err;
      }
    }

    /** Stop the mic, wait for the last phrase to be finalized; resolves to the whole text. */
    async stop() {
      if (this.state === "starting" || this.state === "finishing") {
        this._stopRequested = true;
        return new Promise((resolve) => (this._stopWaiters = [...(this._stopWaiters || []), resolve]));
      }
      if (this.state !== "listening") return this.text;
      this._set("finishing");
      if (this.node) this.node.port.postMessage("flush");
      await new Promise((r) => setTimeout(r, 60));
      this._stopAudio();
      const ws = this.ws;
      if (ws && ws.readyState === 1 && !this._gotDone) {
        await new Promise((resolve) => {
          const timer = setTimeout(resolve, 60000);
          this._done = () => { clearTimeout(timer); resolve(); };
          ws.send(JSON.stringify({ type: "stop" }));
        });
      }
      return this._finished();
    }

    /** Drop everything without waiting for the final text. */
    cancel() {
      if (this.state === "idle") return;
      this._gen++;
      this._finished();
    }

    toggle() {
      return this.state === "idle" ? this.start() : this.stop();
    }

    _stopAudio() {
      try { if (this.source) this.source.disconnect(); } catch {}
      try { if (this.node) this.node.disconnect(); } catch {}
      if (this.media) this.media.getTracks().forEach((t) => t.stop());
      if (this.ctx && this.ctx.state !== "closed") this.ctx.close().catch(() => {});
      this.source = this.node = this.media = this.ctx = null;
    }

    _cleanup() {
      this._stopAudio();
      this._done = null;
      if (this.ws) {
        this.ws.onclose = this.ws.onmessage = this.ws.onerror = null;
        try { this.ws.close(); } catch {}
        this.ws = null;
      }
    }

    /**
     * Dictate into an <input>/<textarea> at the caret: text before and after the caret is
     * kept, the dictated text is inserted between and updated live. Works with React
     * controlled inputs (native setter + `input` event).
     */
    static attach(el, opts = {}) {
      let before = "", after = "";
      const write = (text) => {
        const sep = before && text && !/\s$/.test(before) ? " " : "";
        const tail = after && text && !/^\s/.test(after) ? " " : "";
        const value = before + sep + text + tail + after;
        const proto = Object.getPrototypeOf(el);
        const setter = Object.getOwnPropertyDescriptor(proto, "value");
        if (setter && setter.set) setter.set.call(el, value); else el.value = value;
        el.dispatchEvent(new Event("input", { bubbles: true }));
        const caret = (before + sep + text).length;
        try { el.setSelectionRange(caret, caret); } catch {}
      };
      const d = new SttDictation({
        ...opts,
        onText: (text, info) => {
          write(text);
          if (opts.onText) opts.onText(text, info);
        },
        onState: (state) => {
          if (state === "starting") {
            const v = el.value || "";
            const s = el.selectionStart ?? v.length;
            const e = el.selectionEnd ?? v.length;
            before = v.slice(0, s);
            after = v.slice(e);
          }
          if (opts.button) {
            opts.button.dataset.state = state;
            opts.button.setAttribute("aria-pressed", String(state === "listening"));
          }
          if (opts.onState) opts.onState(state);
        },
      });
      if (opts.button) {
        opts.button.dataset.state = "idle";
        opts.button.addEventListener("click", (e) => {
          e.preventDefault();
          d.toggle().catch(() => {});
        });
      }
      return d;
    }
  }

  global.SttDictation = SttDictation;
})(typeof window !== "undefined" ? window : globalThis);
