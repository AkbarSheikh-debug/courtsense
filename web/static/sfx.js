// Presentation sound design, synthesised with WebAudio (no files): transition whooshes, a low impact, a point stinger,
// soft ticks for count-ups. The match video keeps its own real audio (ball, crowd); these only accent the graphics.
let ctx = null, master = null, noise = null;
export const SFX = { on: true };

function init() {
  if (ctx) return ctx;
  const AC = window.AudioContext || window.webkitAudioContext; if (!AC) return null;
  ctx = new AC(); master = ctx.createGain(); master.gain.value = 0.55;
  // gentle room: feedback delay into a lowpass
  const dl = ctx.createDelay(); dl.delayTime.value = 0.11; const fb = ctx.createGain(); fb.gain.value = 0.28;
  const lp = ctx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 2400;
  master.connect(ctx.destination); master.connect(dl); dl.connect(lp); lp.connect(fb); fb.connect(dl); lp.connect(ctx.destination);
  noise = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
  const d = noise.getChannelData(0); let b = 0; for (let i = 0; i < d.length; i++) { b = 0.97 * b + 0.03 * (Math.random() * 2 - 1); d[i] = b * 6; }
  return ctx;
}
export function unlock() { const c = init(); if (c && c.state === "suspended") c.resume(); }

const ok = () => SFX.on && init() && ctx.state === "running";

export function whoosh(dur = 0.45, up = true) {
  if (!ok()) return; const t = ctx.currentTime;
  const src = ctx.createBufferSource(); src.buffer = noise;
  const bp = ctx.createBiquadFilter(); bp.type = "bandpass"; bp.Q.value = 1.4;
  bp.frequency.setValueAtTime(up ? 300 : 2600, t); bp.frequency.exponentialRampToValueAtTime(up ? 2600 : 300, t + dur);
  const g = ctx.createGain(); g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.5, t + dur * 0.45); g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  src.connect(bp); bp.connect(g); g.connect(master); src.start(t); src.stop(t + dur + 0.05);
}

export function impact(level = 1) {
  if (!ok()) return; const t = ctx.currentTime;
  const o = ctx.createOscillator(); o.type = "sine"; o.frequency.setValueAtTime(110, t); o.frequency.exponentialRampToValueAtTime(38, t + 0.5);
  const g = ctx.createGain(); g.gain.setValueAtTime(0.9 * level, t); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.7);
  o.connect(g); g.connect(master); o.start(t); o.stop(t + 0.75);
  const n = ctx.createBufferSource(); n.buffer = noise; const lp = ctx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 900;
  const ng = ctx.createGain(); ng.gain.setValueAtTime(0.35 * level, t); ng.gain.exponentialRampToValueAtTime(0.0001, t + 0.25);
  n.connect(lp); lp.connect(ng); ng.connect(master); n.start(t); n.stop(t + 0.3);
}

export function stinger(bright = true) {
  if (!ok()) return; const t = ctx.currentTime;
  const notes = bright ? [523.25, 659.25, 783.99, 1046.5] : [440, 554.37, 659.25, 880];
  notes.forEach((f, i) => {
    const o = ctx.createOscillator(), o2 = ctx.createOscillator(), g = ctx.createGain(), s = t + i * 0.075;
    o.type = "triangle"; o2.type = "sine"; o.frequency.value = f; o2.frequency.value = f * 2.005;
    g.gain.setValueAtTime(0.0001, s); g.gain.exponentialRampToValueAtTime(0.22, s + 0.02); g.gain.exponentialRampToValueAtTime(0.0001, s + 0.9);
    o.connect(g); o2.connect(g); g.connect(master); o.start(s); o2.start(s); o.stop(s + 1); o2.stop(s + 1);
  });
  impact(0.5);
}

export function tick() {
  if (!ok()) return; const t = ctx.currentTime;
  const o = ctx.createOscillator(); o.type = "square"; o.frequency.value = 1800;
  const g = ctx.createGain(); g.gain.setValueAtTime(0.05, t); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.03);
  o.connect(g); g.connect(master); o.start(t); o.stop(t + 0.04);
}
