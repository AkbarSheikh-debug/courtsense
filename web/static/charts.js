// Small canvas charts: radar (Shot DNA), line (match flow), court heatmap/minimap.
const COL = { A: "#3fa7ff", B: "#ff5a5f" };

export function setupCanvas(c, cssH) {
  const dpr = window.devicePixelRatio || 1, w = c.clientWidth || c.parentElement.clientWidth;
  c.width = w * dpr; c.height = cssH * dpr; c.style.height = cssH + "px";
  const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); return [g, w, cssH];
}

export function radar(c, axes, series, labels) {
  const [g, w, hgt] = setupCanvas(c, 260);
  const cx = w / 2, cy = hgt / 2 + 6, R = Math.min(w, hgt) / 2 - 38;
  const max = Math.max(1, ...Object.values(series).flatMap((s) => axes.map((a) => s[a] || 0)));
  g.strokeStyle = "#2a3340"; g.fillStyle = "#8b98a8"; g.font = "11px Segoe UI";
  for (let k = 1; k <= 4; k++) {
    g.beginPath();
    axes.forEach((_, i) => { const a = -Math.PI / 2 + (i / axes.length) * 2 * Math.PI, r = (R * k) / 4;
      const x = cx + r * Math.cos(a), y = cy + r * Math.sin(a); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.closePath(); g.stroke();
  }
  axes.forEach((ax, i) => { const a = -Math.PI / 2 + (i / axes.length) * 2 * Math.PI;
    g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + R * Math.cos(a), cy + R * Math.sin(a)); g.stroke();
    const lx = cx + (R + 16) * Math.cos(a), ly = cy + (R + 12) * Math.sin(a);
    g.textAlign = Math.abs(Math.cos(a)) < 0.2 ? "center" : Math.cos(a) > 0 ? "left" : "right";
    g.fillText((labels && labels[ax]) || ax, lx, ly + 4); });
  for (const [team, s] of Object.entries(series)) {
    g.beginPath();
    axes.forEach((ax, i) => { const a = -Math.PI / 2 + (i / axes.length) * 2 * Math.PI, r = (R * (s[ax] || 0)) / max;
      const x = cx + r * Math.cos(a), y = cy + r * Math.sin(a); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.closePath(); g.strokeStyle = COL[team]; g.lineWidth = 2; g.stroke();
    g.globalAlpha = 0.18; g.fillStyle = COL[team]; g.fill(); g.globalAlpha = 1; g.lineWidth = 1;
  }
}

export function flow(c, data, tNow, onSeek) {
  const [g, w, hgt] = setupCanvas(c, 150);
  const pad = 26, t = data.t || [];
  if (!t.length) return;
  const tmax = t[t.length - 1] + 2, vals = [...(data.A || []), ...(data.B || [])].filter((v) => v != null);
  const vmax = Math.max(5, ...vals);
  const X = (s) => pad + ((w - pad - 6) * s) / tmax, Y = (v) => hgt - 18 - ((hgt - 30) * v) / vmax;
  g.strokeStyle = "#2a3340"; g.fillStyle = "#8b98a8"; g.font = "10px Segoe UI";
  for (let v = 0; v <= vmax; v += Math.ceil(vmax / 3)) { g.beginPath(); g.moveTo(pad, Y(v)); g.lineTo(w, Y(v)); g.stroke(); g.fillText(v.toFixed(0), 2, Y(v) + 3); }
  for (const team of ["A", "B"]) {
    g.beginPath(); let started = false;
    (data[team] || []).forEach((v, i) => { if (v == null) { started = false; return; } const x = X(t[i]), y = Y(v);
      started ? g.lineTo(x, y) : g.moveTo(x, y); started = true; });
    g.strokeStyle = COL[team]; g.lineWidth = 1.6; g.stroke(); g.lineWidth = 1;
  }
  for (const s of data.shots || []) { g.fillStyle = COL[s.team] || "#ccc"; g.fillRect(X(s.t) - 1, hgt - 12 + (s.team === "B" ? 5 : 0), 2, 4); }
  if (tNow != null) { g.strokeStyle = "#fff"; g.beginPath(); g.moveTo(X(tNow), 4); g.lineTo(X(tNow), hgt - 14); g.stroke(); }
  c.onclick = (e) => { const r = c.getBoundingClientRect(); onSeek && onSeek(((e.clientX - r.left - pad) / (w - pad - 6)) * tmax); };
}

// top-down court: far end at the top
export class CourtMap {
  constructor(canvas, court) { this.c = canvas; this.court = court; this.heat = null; }
  layout() {
    const [g, w] = setupCanvas(this.c, Math.min(520, (this.c.clientWidth || 360) * 2 * 0.92 + 20));
    const hgt = this.c.clientHeight; this.g = g; this.w = w; this.h = hgt;
    this.s = Math.min((w - 20) / this.court.width, (hgt - 20) / this.court.length);
    this.ox = (w - this.court.width * this.s) / 2; this.oy = (hgt - this.court.length * this.s) / 2;
  }
  P(x, y) { return [this.ox + (x + this.court.width / 2) * this.s, this.oy + (this.court.length / 2 - y) * this.s]; }
  draw({ players = [], ball = null, bounces = [], heat = null, heatColor = "#3fa7ff", trail = [] } = {}) {
    if (!this.g) this.layout();
    const g = this.g, C = this.court, hw = C.width / 2, hl = C.length / 2, s = C.service_line;
    g.clearRect(0, 0, this.w, this.h);
    g.fillStyle = "#1f4a7a"; const [x0, y0] = this.P(-hw, hl); g.fillRect(x0, y0, C.width * this.s, C.length * this.s);
    if (heat) this.drawHeat(heat, heatColor);
    g.strokeStyle = "rgba(255,255,255,.85)"; g.lineWidth = 1.5;
    const L = (a, b) => { const p = this.P(...a), q = this.P(...b); g.beginPath(); g.moveTo(...p); g.lineTo(...q); g.stroke(); };
    L([-hw, -hl], [hw, -hl]); L([-hw, hl], [hw, hl]); L([-hw, -hl], [-hw, hl]); L([hw, -hl], [hw, hl]);
    L([-hw, -s], [hw, -s]); L([-hw, s], [hw, s]); L([0, -s], [0, s]);
    g.lineWidth = 3; g.strokeStyle = "#e6edf3"; L([-hw - 0.3, 0], [hw + 0.3, 0]); g.lineWidth = 1;
    for (const b of bounces) { const [x, y] = this.P(b.x, b.y); g.strokeStyle = "#e6ff3c"; g.beginPath();
      g.moveTo(x - 4, y - 4); g.lineTo(x + 4, y + 4); g.moveTo(x + 4, y - 4); g.lineTo(x - 4, y + 4); g.stroke(); }
    if (trail.length > 1) { g.strokeStyle = "rgba(230,255,60,.6)"; g.beginPath();
      trail.forEach((p, i) => { const [x, y] = this.P(p[0], p[1]); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.stroke(); }
    for (const p of players) { const [x, y] = this.P(p.x, p.y);
      g.fillStyle = COL[p.pid[0]] || "#ccc"; g.beginPath(); g.arc(x, y, 7, 0, 7); g.fill();
      g.fillStyle = "#fff"; g.font = "10px Segoe UI"; g.fillText(p.pid, x + 9, y + 3); }
    if (ball) { const [x, y] = this.P(ball[0], ball[1]); g.fillStyle = "#e6ff3c"; g.beginPath(); g.arc(x, y, 4, 0, 7); g.fill();
      if (ball[2] != null) { g.fillStyle = "#e6ff3c"; g.font = "11px Segoe UI"; g.fillText(`${ball[2].toFixed(1)} m`, x + 7, y - 6); } }
  }
  drawHeat(H, color) {
    const g = this.g, nx = H.length, ny = H[0].length, C = this.court;
    let mx = 0; for (const r of H) for (const v of r) mx = Math.max(mx, v);
    if (!mx) return;
    const cw = (C.width / nx) * this.s, ch = (C.length / ny) * this.s;
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      const v = H[i][j] / mx; if (v < 0.04) continue;
      const [x, y] = this.P(-C.width / 2 + (i * C.width) / nx, -C.length / 2 + ((j + 1) * C.length) / ny);
      g.globalAlpha = Math.min(0.85, v); g.fillStyle = color; g.fillRect(x, y, cw + 0.5, ch + 0.5);
    }
    g.globalAlpha = 1;
  }
}
