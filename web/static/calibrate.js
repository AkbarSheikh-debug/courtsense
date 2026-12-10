// Manual court calibration: pick named court keypoints on a frame (floor + heights), preview the fitted
// camera as a projected wireframe, then save -> the pipeline re-runs from calibration onward.
// Aids: a perspective court locator showing where the selected point is, a magnifier loupe, the automatic
// calibration's estimate as a ghost target, "load auto points" + drag-to-adjust.
import { $, h, api, toast, watchJob, jobLine } from "./app.js";
import { makeCamera } from "./geom.js";

const NICE = {
  floor_near_l: "near-left corner", floor_near_r: "near-right corner", floor_far_l: "far-left corner",
  floor_far_r: "far-right corner", floor_net_l: "net / left wall", floor_net_r: "net / right wall",
  floor_svc_near_l: "near service line / left wall", floor_svc_near_r: "near service line / right wall",
  floor_svc_far_l: "far service line / left wall", floor_svc_far_r: "far service line / right wall",
  floor_svc_near_c: "near service T", floor_svc_far_c: "far service T",
  net_post_l: "left net post top · 0.92 m", net_post_r: "right net post top · 0.92 m", net_top_c: "net centre top · 0.88 m",
  wall_far_glass_l: "far glass top-left · 3 m", wall_far_glass_r: "far glass top-right · 3 m",
  wall_far_mesh_l: "far mesh top-left · 4 m", wall_far_mesh_r: "far mesh top-right · 4 m",
  wall_near_glass_l: "near glass top-left · 3 m", wall_near_glass_r: "near glass top-right · 3 m",
};
const GROUPS = [["Floor", (n) => n.startsWith("floor_")], ["Net", (n) => n.startsWith("net_")], ["Glass & mesh", (n) => n.startsWith("wall_")]];

// schematic camera for the locator: behind and above the near glass, like a typical broadcast rig
function schematic(p, w, hgt) {
  const C = [0, -23, 10], T = [0, 1.2, 0.8];
  const f = norm(sub(T, C)), r = norm(cross(f, [0, 0, 1])), u = cross(r, f);
  const d = sub(p, C), z = dot(d, f), fl = 1.12 * w;
  return [w / 2 + (fl * dot(d, r)) / z, hgt * 0.5 - (fl * dot(d, u)) / z];
}
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(...a); return a.map((v) => v / l); };

export async function renderCalibration(root, mid) {
  root.innerHTML = "";
  $("#crumbs").textContent = `/ ${mid} / calibration`;
  const court = await api("/api/court");
  let match = null; try { match = await api(`/api/matches/${mid}/match.json`); } catch {}
  const names = Object.keys(NICE).filter((n) => court.keypoints[n]);
  const autoCam = match?.camera ? makeCamera(match.camera) : null;
  const pts = {};
  let sel = names[0], segs = null, frameN = match?.meta?.start_frame || 0, mouse = null, drag = null, isNew = false, fit = null;
  const img = h("img", { src: `/api/matches/${mid}/frame/${frameN}.jpg` });
  const cv = h("canvas", {});
  const listEl = h("div", { class: "kplist" });
  const loc = h("canvas", { class: "locator" });
  const selName = h("div", { class: "selname" });
  const stat = h("div", { class: "calq" });
  const tlabel = h("span", { class: "muted" });
  const slider = h("input", { type: "range", min: 0, max: match?.meta?.n_frames || 10000, value: frameN,
    oninput: (e) => (tlabel.textContent = `frame ${e.target.value}`),
    onchange: (e) => { frameN = +e.target.value; img.src = `/api/matches/${mid}/frame/${frameN}.jpg`; } });
  const calib = match?.calibration || {};
  root.append(h("div", { class: "cal" },
    h("div", { class: "card calmain" },
      h("div", { class: "calbar" }, h("b", {}, "Court calibration"),
        h("span", { class: "muted" }, "click = place · drag = adjust · right-click = remove · the loupe magnifies under the cursor"), h("span", { class: "spacer" }),
        autoCam ? h("button", { onclick: loadAuto, title: "start from the automatic calibration and only fix what is off" }, "⟲ load auto points") : "",
        h("button", { onclick: () => { for (const k in pts) delete pts[k]; segs = null; refresh(); } }, "clear")),
      h("div", { class: "imgwrap" }, img, cv),
      h("div", { class: "calscrub" }, h("span", { class: "muted" }, "frame"), slider, tlabel)),
    h("div", { class: "calside" },
      h("div", { class: "card" }, h("div", { class: "lbl" }, "where is it?"), loc, selName),
      h("div", { class: "card" }, h("div", { class: "lbl" }, "fit quality"), stat,
        h("div", { class: "toolbar" }, h("button", { onclick: preview }, "Preview fit"), h("button", { class: "primary", onclick: save }, "Save & re-run"),
          h("a", { class: "btn", href: `#/m/${mid}` }, "Back")), h("div", { id: "calstat", class: "muted" })),
      h("div", { class: "card" }, listEl))));

  const W = () => match?.meta?.width || img.naturalWidth, H = () => match?.meta?.height || img.naturalHeight;
  const renderStat = () => {
    const rm = fit ? fit.rmse_px : calib.rmse_px, src = fit ? "manual preview" : calib.source || "–";
    const q = rm == null ? 0 : Math.max(0, Math.min(1, 1 - rm / 12)), col = rm == null ? "#6b7785" : rm < 3 ? "#3ddc97" : rm < 7 ? "#ffb547" : "#ff5a5f";
    const nF = Object.keys(pts).filter((n) => n.startsWith("floor_")).length, nH = Object.keys(pts).length - nF;
    stat.innerHTML = "";
    stat.append(h("div", { class: "gauge", style: { "--q": q, "--c": col } }, h("b", {}, rm != null ? rm.toFixed(2) : "–"), h("small", {}, "px RMSE")),
      h("div", { class: "qmeta" }, h("div", {}, "source ", h("b", {}, src)),
        fit ? h("div", {}, "camera height ", h("b", {}, `${fit.camera_height_m.toFixed(2)} m`)) : "",
        h("div", {}, "floor points ", h("b", { class: nF >= 4 ? "ok" : "" }, `${nF}`), " / 4+"),
        h("div", {}, "height points ", h("b", {}, nH)),
        calib.low_confidence && !fit ? h("div", { class: "flag" }, "auto fit is low confidence — add points") : ""));
  };
  const renderList = () => {
    listEl.innerHTML = "";
    for (const [g, test] of GROUPS) {
      const ns = names.filter(test); if (!ns.length) continue;
      const done = ns.filter((n) => pts[n]).length;
      listEl.append(h("div", { class: "kpg" }, h("span", {}, g), h("span", { class: "prog" }, h("i", { style: { width: `${(100 * done) / ns.length}%` } })), h("small", {}, `${done}/${ns.length}`)));
      for (const n of ns) listEl.append(h("div", { class: `kp ${n === sel ? "sel" : ""} ${pts[n] ? "has" : ""}`, onclick: () => { sel = n; refresh(); } },
        h("span", { class: "kd" }), h("span", {}, NICE[n]), pts[n] ? h("span", { class: "done" }, "✓") : ""));
    }
    selName.innerHTML = "";
    selName.append(h("small", {}, "selected"), h("b", {}, NICE[sel]), h("span", { class: "muted" }, ` (${court.keypoints[sel].map((v) => v.toFixed(2)).join(", ")} m)`));
  };
  const drawLocator = () => {
    const w = loc.clientWidth || 300, hh = Math.round(w * 0.62), dpr = devicePixelRatio || 1;
    loc.width = w * dpr; loc.height = hh * dpr; loc.style.height = hh + "px";
    const g = loc.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const P = (p) => schematic(p, w, hh);
    const fl = [[-5, -10, 0], [5, -10, 0], [5, 10, 0], [-5, 10, 0]].map(P);
    const grd = g.createLinearGradient(0, fl[2][1], 0, fl[0][1]); grd.addColorStop(0, "#173a66"); grd.addColorStop(1, "#1f4d86");
    g.fillStyle = grd; g.beginPath(); fl.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.closePath(); g.fill();
    for (const [a, b] of court.wireframe) { const pa = P(a), pb = P(b), tall = a[2] > 0.5 || b[2] > 0.5;
      g.strokeStyle = tall ? "rgba(140,190,255,.35)" : "rgba(255,255,255,.7)"; g.lineWidth = tall ? 1 : 1.3; g.beginPath(); g.moveTo(...pa); g.lineTo(...pb); g.stroke(); }
    for (const n of names) { const p = P(court.keypoints[n]), on = n === sel;
      if (on) { const t = performance.now() / 400; g.strokeStyle = "rgba(217,255,61,.55)"; g.lineWidth = 2;
        g.beginPath(); g.arc(p[0], p[1], 8 + 3 * Math.sin(t), 0, 7); g.stroke(); }
      g.fillStyle = on ? "#d9ff3d" : pts[n] ? "#3ddc97" : "rgba(255,255,255,.45)"; g.beginPath(); g.arc(p[0], p[1], on ? 5 : 3.2, 0, 7); g.fill(); }
    g.fillStyle = "rgba(255,255,255,.5)"; g.font = "600 9.5px Inter, Segoe UI"; g.textAlign = "center"; g.fillText("CAMERA SIDE", w / 2, hh - 4);
  };
  loc.addEventListener("click", (e) => { const r = loc.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    let best = null, bd = 18; for (const n of names) { const p = schematic(court.keypoints[n], r.width, r.height), d = Math.hypot(p[0] - x, p[1] - y); if (d < bd) { bd = d; best = n; } }
    if (best) { sel = best; refresh(); } });
  const draw = () => {
    const r = img.getBoundingClientRect(); if (!r.width) return;
    const dpr = devicePixelRatio || 1; cv.width = r.width * dpr; cv.height = r.height * dpr;
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const s = r.width / W();
    const line = (poly, col, lw) => { g.strokeStyle = col; g.lineWidth = lw; g.beginPath(); let st = false;
      for (const p of poly) { if (!p || p[0] == null) { st = false; continue; } st ? g.lineTo(p[0] * s, p[1] * s) : g.moveTo(p[0] * s, p[1] * s); st = true; } g.stroke(); };
    if (segs) for (const sg of segs) line(sg, "rgba(79,139,255,.95)", 1.6);
    else if (autoCam) for (const [a, b] of court.wireframe) { const poly = []; for (let i = 0; i <= 20; i++) { const t = i / 20; poly.push(autoCam.project([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t])); } line(poly, "rgba(61,220,151,.45)", 1); }
    // ghost target: where the automatic calibration thinks the selected point is
    if (autoCam && !pts[sel]) { const q = autoCam.project(court.keypoints[sel]);
      if (q && q[0] != null) { const x = q[0] * s, y = q[1] * s; g.setLineDash([4, 4]); g.strokeStyle = "rgba(217,255,61,.8)"; g.lineWidth = 1.5;
        g.beginPath(); g.arc(x, y, 14, 0, 7); g.stroke(); g.setLineDash([]); g.beginPath(); g.moveTo(x - 20, y); g.lineTo(x - 8, y); g.moveTo(x + 8, y); g.lineTo(x + 20, y);
        g.moveTo(x, y - 20); g.lineTo(x, y - 8); g.moveTo(x, y + 8); g.lineTo(x, y + 20); g.stroke();
        tag(g, x + 18, y - 18, "auto estimate", "rgba(217,255,61,.9)", "#0d1117"); } }
    for (const [n, p] of Object.entries(pts)) { const x = p[0] * s, y = p[1] * s, on = n === sel;
      g.fillStyle = on ? "#d9ff3d" : "#ff5470"; g.shadowColor = g.fillStyle; g.shadowBlur = 10; g.beginPath(); g.arc(x, y, on ? 6 : 4.5, 0, 7); g.fill(); g.shadowBlur = 0;
      g.strokeStyle = "#0d1117"; g.lineWidth = 1.5; g.stroke();
      tag(g, x + 9, y - 9, NICE[n].split(" · ")[0], on ? "#d9ff3d" : "rgba(13,17,23,.85)", on ? "#0d1117" : "#fff"); }
    // magnifier loupe
    if (mouse && img.naturalWidth) { const R = 66, Z = 3.2, k = img.naturalWidth / r.width;
      const cx = mouse[0] + (mouse[0] > r.width - 170 ? -95 : 95), cy = Math.max(R + 4, Math.min(r.height - R - 4, mouse[1] - 70));
      g.save(); g.beginPath(); g.arc(cx, cy, R, 0, 7); g.clip();
      g.drawImage(img, (mouse[0] - R / Z) * k, (mouse[1] - R / Z) * k, ((2 * R) / Z) * k, ((2 * R) / Z) * k, cx - R, cy - R, 2 * R, 2 * R);
      g.strokeStyle = "rgba(217,255,61,.9)"; g.lineWidth = 1; g.beginPath(); g.moveTo(cx - 10, cy); g.lineTo(cx + 10, cy); g.moveTo(cx, cy - 10); g.lineTo(cx, cy + 10); g.stroke();
      g.restore(); g.strokeStyle = "rgba(255,255,255,.85)"; g.lineWidth = 2.5; g.beginPath(); g.arc(cx, cy, R, 0, 7); g.stroke();
      const [mx, my] = mouse; g.strokeStyle = "#d9ff3d"; g.lineWidth = 1.2; g.beginPath();  // precise crosshair at the real cursor
      g.moveTo(mx - 9, my); g.lineTo(mx - 3, my); g.moveTo(mx + 3, my); g.lineTo(mx + 9, my); g.moveTo(mx, my - 9); g.lineTo(mx, my - 3); g.moveTo(mx, my + 3); g.lineTo(mx, my + 9); g.stroke(); }
  };
  function tag(g, x, y, text, bg, fg) {
    g.font = "700 11px Inter, Segoe UI"; const w = g.measureText(text).width + 10;
    g.fillStyle = bg; g.beginPath(); g.roundRect(x, y - 9, w, 17, 5); g.fill(); g.fillStyle = fg; g.fillText(text, x + 5, y + 3.5);
  }
  const refresh = () => { renderList(); renderStat(); draw(); };
  img.onload = draw;
  const onResize = () => { draw(); drawLocator(); }; window.addEventListener("resize", onResize);
  let alive = true; const anim = () => { if (!alive || !loc.isConnected) return (alive = false, window.removeEventListener("resize", onResize)); drawLocator(); requestAnimationFrame(anim); };
  requestAnimationFrame(anim);
  const toImg = (e) => { const r = cv.getBoundingClientRect(), s = W() / r.width; return [(e.clientX - r.left) * s, (e.clientY - r.top) * s, s]; };
  const nearest = (x, y, s) => { let best = null, bd = 12 * s; for (const [n, p] of Object.entries(pts)) { const d = Math.hypot(p[0] - x, p[1] - y); if (d < bd) { bd = d; best = n; } } return best; };
  cv.addEventListener("mousedown", (e) => { if (e.button) return; const [x, y, s] = toImg(e); const n = nearest(x, y, s);
    if (n) { drag = n; sel = n; isNew = false; renderList(); } else { isNew = !pts[sel]; pts[sel] = [x, y]; drag = sel; } segs = null; draw(); });
  cv.addEventListener("mousemove", (e) => { const r = cv.getBoundingClientRect(); mouse = [e.clientX - r.left, e.clientY - r.top];
    if (drag) { const [x, y] = toImg(e); pts[drag] = [x, y]; } draw(); });
  window.addEventListener("mouseup", () => { if (!drag) return;
    drag = null;
    if (isNew) { const next = names.find((n, i) => i > names.indexOf(sel) && !pts[n]); if (next) sel = next; }  // advance to the next missing point
    refresh(); });
  cv.addEventListener("mouseleave", () => { mouse = null; draw(); });
  cv.addEventListener("contextmenu", (e) => { e.preventDefault(); const [x, y, s] = toImg(e); const n = nearest(x, y, 2.5 * s);
    if (n) { delete pts[n]; sel = n; segs = null; refresh(); } });
  function loadAuto() {
    for (const n of names) { const q = autoCam.project(court.keypoints[n]);
      if (q && q[0] != null && q[0] >= 0 && q[1] >= 0 && q[0] < W() && q[1] < H()) pts[n] = [q[0], q[1]]; }
    toast(`loaded ${Object.keys(pts).length} points from the automatic fit — drag any that are off`); refresh();
  }
  async function preview() {
    try { const r = await api(`/api/matches/${mid}/calibration/preview`, { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ points: pts, width: W(), height: H() }) });
      segs = r.segments; fit = r; refresh();
    } catch (e) { toast(e.message); }
  }
  async function save() {
    try { const r = await api(`/api/matches/${mid}/calibration`, { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ points: pts, width: W(), height: H(), rerun: true }) });
      toast(`saved (RMSE ${r.rmse_px.toFixed(2)} px) — re-running analysis`);
      watchJob(r.job, (j) => { $("#calstat").textContent = jobLine(j).text; if (j.status === "done") location.hash = `#/m/${mid}`; });
    } catch (e) { toast(e.message); }
  }
  refresh(); drawLocator();
}
