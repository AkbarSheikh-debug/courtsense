// SHOWTIME: a full-screen, auto-directed presentation of an analysed match, made for an audience.
// Start screen -> cinematic intro (player cards cut from the footage, headline numbers) -> rally after rally with a
// broadcast score bug and shot ticker (smart slow-motion on the big hits) -> after every point a point card with an
// instant 3D replay and the rally's numbers -> final summary with an MVP, duels and the top moments.
// Two programmes: HIGHLIGHTS (countdown of the best rallies) and FULL MATCH. Keys: space, ←/→, H, M, F, Esc.
import { $, h, api, toast } from "./app.js";
import { makeCamera } from "./geom.js";
import { buildLive, TEAM, SHOT } from "./live.js";
import { Replay3D } from "./replay3d.js";
import { loadNames, pn, ps, tn } from "./names.js";
import { courtSvg, rallyChain, fromHTML, ABBR } from "./match.js";
import { SFX, unlock, whoosh, impact, stinger, tick } from "./sfx.js";

class Cancel extends Error {}
const OVERHEAD = new Set(["bandeja", "vibora", "smash", "smash_por3", "smash_por4"]);
const REASON = { double_bounce: "double bounce", out: "out", wall_before_floor: "glass before floor", net: "into the net",
  unreturned: "unreturned", own_wall: "own glass", unforced: "error", unknown: "point" };
const vs = (s) => (s.speed_kmh >= 15 && s.speed_kmh < 159 ? s.speed_kmh : null);
const pad2 = (n) => String(n).padStart(2, "0");

export async function renderShow(root, mid) {
  const [m] = await Promise.all([api(`/api/matches/${mid}/match.json`), loadNames(mid)]);
  const fps = m.fps, cam = makeCamera(m.camera), chunkN = m.chunk, f0 = m.meta.start_frame || 0;
  const chunks = new Map(), pending = new Set();
  const getChunk = (k) => {
    if (chunks.has(k)) return chunks.get(k);
    if (!pending.has(k)) { pending.add(k); api(`/api/matches/${mid}/chunks/${k}.json`).then((d) => { chunks.set(k, d); pending.delete(k); }).catch(() => pending.delete(k)); }
    return null;
  };
  const getFrame = (f) => { const c = getChunk(Math.floor(f / chunkN)); return c ? c[String(f)] : null; };

  // ---------- data
  const rallies = m.rallies.filter((r) => r.hit_frames?.length);
  const shotsOf = (r) => m.shots.filter((s) => s.rally === r.id).sort((a, b) => a.frame - b.frame);
  const glassOf = (r) => m.events.filter((e) => (e.type === "back_glass" || e.type === "side_glass") && e.frame >= r.start_frame && e.frame <= r.end_frame).length;
  const feat = new Map(rallies.map((r) => { const sh = shotsOf(r), top = Math.max(0, ...sh.map(vs).filter(Boolean));
    const glass = glassOf(r), over = sh.filter((s) => OVERHEAD.has(s.shot)).length;
    return [r.id, { sh, top, glass, over, score: sh.length + top / 25 + 0.7 * glass + 1.2 * over + (r.winner ? 0.5 : 0) }]; }));
  const parseScore = (s) => { const p = (s || "").split("|").map((x) => x.trim()).filter(Boolean);
    const pts = (p[p.length - 1] || "0-0").split("-"), gm = (p[p.length - 2] || "0-0").split("-"); return { pts, gm }; };
  const fastest = Math.max(0, ...m.shots.map(vs).filter(Boolean));
  const nBounce = m.events.filter((e) => e.type === "floor_bounce").length;

  // highlights: the best rallies as a countdown, each with the reason it was picked
  const nH = Math.min(5, Math.max(Math.min(3, rallies.length), Math.round(rallies.length / 6)));
  const chosen = [...rallies].sort((a, b) => feat.get(b.id).score - feat.get(a.id).score).slice(0, nH);
  // each highlight gets a distinct reason: categories pick greedily among the not-yet-labelled rallies
  const why = new Map();
  const CATS = [["PLAY OF THE CLIP", "score", (F, r) => `${F.sh.length} shots${F.top ? " · " + Math.round(F.top) + " km/h top" : ""}`],
    ["FASTEST SHOT", "top", (F) => `${Math.round(F.top)} km/h`], ["LONGEST RALLY", "len", (F, r) => `${F.sh.length} shots · ${(r.duration_s || 0).toFixed(1)} s`],
    ["OFF THE GLASS", "glass", (F) => `${F.glass} wall rebounds`], ["OVERHEAD BARRAGE", "over", (F) => `${F.over} overheads`]];
  for (const [title, k, sub] of CATS) {
    const free = chosen.filter((r) => !why.has(r.id)); if (!free.length) break;
    const val = (r) => (k === "len" ? feat.get(r.id).sh.length : feat.get(r.id)[k]);
    const best = free.reduce((a, r) => (val(r) > val(a) ? r : a), free[0]);
    if (val(best) > 0) why.set(best.id, [title, sub(feat.get(best.id), best)]);
  }
  for (const r of chosen) if (!why.has(r.id)) why.set(r.id, ["BIG POINT", `${feat.get(r.id).sh.length} shots`]);
  const countdown = [...chosen].sort((a, b) => feat.get(a.id).score - feat.get(b.id).score);   // #N ... #1

  // ---------- DOM
  document.body.classList.add("show");
  root.innerHTML = "";
  const video = h("video", { src: `/api/matches/${mid}/video`, preload: "auto", playsinline: true });
  const live = buildLive(m, mid, video, getFrame, cam, { lite: true });
  Object.assign(live.show, { trails: true, partners: false });
  const bugEl = h("div", { class: "st-bug" }), ticker = h("div", { class: "st-ticker" }), card = h("div", { class: "st-card" });
  const tag = h("div", { class: "st-tag" }), prog = h("div", { class: "st-prog" }), flash = h("div", { class: "st-flash" });
  live.stage.addEventListener("click", () => togglePause());
  const frame = h("div", { class: "st-frame" }, live.stage, tag, bugEl, ticker, prog, flash, card);
  const ctl = h("div", { class: "st-ctl" });
  const st = h("div", { class: "st" }, frame, ctl);
  root.append(st);

  // ---------- state + timing helpers (cancellable, pausable, skippable)
  const r3dHost = h("div", { class: "r3d-host" });
  let runId = 0, skipFlag = false, paused = false, mode = "highlights", list = [], idx = 0, r3d = null, alive = true;
  const curF = () => Math.round(video.currentTime * fps);
  const wait = (ms, run) => new Promise((res, rej) => { let t = 0, last = performance.now();
    const step = () => { if (run !== runId || !alive) return rej(new Cancel()); const now = performance.now(); if (!paused) t += now - last; last = now;
      if (skipFlag) { skipFlag = false; return res("skip"); } if (t >= ms) return res("done"); requestAnimationFrame(step); }; requestAnimationFrame(step); });
  const until = (cond, run) => new Promise((res, rej) => {
    const step = () => { if (run !== runId || !alive) return rej(new Cancel());
      if (skipFlag) { skipFlag = false; return res("skip"); } if (cond()) return res("done"); requestAnimationFrame(step); }; requestAnimationFrame(step); });
  const seekTo = async (f, run) => { getChunk(Math.floor(f / chunkN)); video.currentTime = f / fps;
    await until(() => !video.seeking && video.readyState >= 3 && getFrame(f) != null, run); };
  const blur = (on) => live.stage.classList.toggle("st-blur", on);
  const cardShow = (el, cls = "") => { card.innerHTML = ""; card.append(el); card.className = `st-card on ${cls}`; };
  const cardHide = async (run) => { card.classList.add("out"); await wait(450, run).catch(() => {}); card.className = "st-card"; card.innerHTML = ""; };

  // render loop: overlay + chunk prefetch
  const loop = () => { if (!alive || !live.frame()) return; getChunk(Math.floor(curF() / chunkN) + 1); requestAnimationFrame(loop); };
  requestAnimationFrame(loop);

  // ---------- broadcast graphics
  let bugState = null;
  function bug(r, after = false, label = "") {
    const sc = parseScore(after ? r.score_after : r.score_before), srv = r.server?.[0];
    const key = `${r.id}|${after}|${label}`; if (key === bugState) return; bugState = key;
    const row = (t, i) => h("div", { class: `row ${t}` }, h("i", { class: "bar" }), h("span", { class: "nm" }, tn(t)), h("span", { class: `srv${srv === t ? " on" : ""}` }),
      h("span", { class: "gm" }, sc.gm[i] ?? "0"), h("b", { class: `pt${after && r.winner === t ? " won" : ""}` }, sc.pts[i] ?? "0"));
    bugEl.innerHTML = "";
    bugEl.append(h("div", { class: "logo" }, h("span", { class: "mk" }), "COURTSENSE"), row("A", 0), row("B", 1),
      h("div", { class: "foot" }, label || `RALLY ${r.id + 1}`, h("em", {}, after ? "FINAL" : "LIVE")));
    bugEl.className = "st-bug on";
  }
  let tickKey = null;
  function showTicker(s) {
    const key = s.frame; if (key === tickKey) return; tickKey = key;
    const sp = vs(s);
    ticker.innerHTML = "";
    ticker.append(h("i", { class: "bar", style: { background: TEAM[s.team] } }), h("span", { class: "ab", style: { color: TEAM[s.team] } }, ABBR[s.shot] || "•"),
      h("div", { class: "tx" }, h("b", {}, SHOT[s.shot] || s.shot), h("small", {}, pn(s.player))),
      sp ? h("div", { class: "sp" }, h("b", {}, Math.round(sp)), h("small", {}, "KM/H")) : "");
    ticker.className = "st-ticker"; void ticker.offsetWidth; ticker.className = `st-ticker on ${s.team}`;
  }
  function progress() {
    prog.innerHTML = "";
    list.forEach((r, i) => prog.append(h("i", { class: `${i < idx ? "done" : i === idx ? "cur" : ""} ${r.winner || ""}`, title: `rally ${r.id + 1}`,
      onclick: () => jumpTo(i) })));
  }
  const photos = {};                                    // player crops cut once (intro) and reused (summary)
  const photo = (pid) => { const src = photos[pid]; if (!src) return null; const c = h("canvas", { width: 240, height: 300, class: "crop" });
    c.getContext("2d").drawImage(src, 0, 0); return c; };
  function crop(pid, f) {
    const p = getFrame(f)?.p?.[pid]; if (!p) return null;
    const [x1, y1, x2, y2] = p, bh = (y2 - y1) * 1.2, bw = bh * 0.8, cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
    const c = h("canvas", { width: 240, height: 300, class: "crop" });
    try { c.getContext("2d").drawImage(video, cx - bw / 2, cy - bh / 2, bw, bh, 0, 0, 240, 300); } catch { /* not decodable */ }
    return c;
  }
  const countUp = (el, to, ms, fmt = (v) => Math.round(v)) => { const t0 = performance.now(); let lastTick = 0;
    const st_ = () => { const k = Math.min(1, (performance.now() - t0) / ms), v = to * (1 - Math.pow(1 - k, 3)); el.textContent = fmt(v);
      if (performance.now() - lastTick > 70 && k < 1) { tick(); lastTick = performance.now(); } if (k < 1 && alive) requestAnimationFrame(st_); }; st_(); };

  // ---------- scenes
  async function intro(run) {
    blur(true);
    let fI = null;
    for (const r of rallies.slice(0, 6)) { const f = (r.serve_frame ?? r.start_frame) + Math.round(0.4 * fps); await seekTo(f, run);
      fI = f; if (Object.keys(getFrame(f)?.p || {}).length >= 4) break; }
    for (const p of m.players) photos[p] = crop(p, fI);
    const crops = Object.fromEntries(m.players.map((p) => [p, photo(p)]));
    const P = m.analytics.players || {};
    const pcard = (pid, i) => { const top = Math.max(0, ...m.shots.filter((s) => s.player === pid).map(vs).filter(Boolean));
      return h("div", { class: `pc ${pid[0]}`, style: { animationDelay: `${2.3 + i * 0.18}s` } }, h("div", { class: "ph" }, crops[pid] || h("div", { class: "crop" })),
        h("div", { class: "nm" }, h("small", {}, pid), pn(pid) === pid ? `PLAYER ${pid}` : pn(pid)),
        h("div", { class: "kv" }, h("span", {}, h("b", {}, P[pid]?.shots_total ?? "–"), "shots"), h("span", {}, h("b", {}, top ? Math.round(top) : "–"), "km/h top"),
          h("span", {}, h("b", {}, P[pid]?.distance_m != null ? Math.round(P[pid].distance_m) : "–"), "m run"))); };
    const nR = h("b", {}, "0"), nS = h("b", {}, "0"), nT = h("b", {}, "0"), nB = h("b", {}, "0");
    const el = h("div", { class: "intro" },
      h("div", { class: "brand" }, h("span", { class: "mk" }), h("span", {}, "COURTSENSE ", h("em", {}, "PRESENTS"))),
      h("div", { class: "title" }, h("span", { class: "tA" }, tn("A")), h("i", {}, "VS"), h("span", { class: "tB" }, tn("B"))),
      h("div", { class: "sub" }, m.meta.name.replace(/_/g, " ")),
      h("div", { class: "teams" }, h("div", { class: "side A" }, ...m.players.filter((p) => p[0] === "A").map(pcard)),
        h("div", { class: "side B" }, ...m.players.filter((p) => p[0] === "B").map((p, i) => pcard(p, i + 2)))),
      h("div", { class: "nums" }, h("div", {}, nR, h("span", {}, "rallies")), h("div", {}, nS, h("span", {}, "shots tracked")),
        h("div", {}, nB, h("span", {}, "bounces")), h("div", {}, nT, h("span", {}, "km/h fastest")),
        h("div", { class: "one" }, "all from ", h("b", {}, "ONE"), " fixed camera")));
    cardShow(el, "dark"); whoosh(0.6);
    const steps = [[1100, () => impact(0.6)], [1200, () => whoosh(0.5)], [2200, () => { countUp(nR, rallies.length, 1400); countUp(nS, m.shots.length, 1600);
      countUp(nB, nBounce, 1600); countUp(nT, fastest, 1800); }], [2600, () => {}]];
    for (const [ms, fn] of steps) { if ((await wait(ms, run)) === "skip") break; fn(); }
    if (card.classList.contains("on")) {
      if ((await wait(1600, run)) !== "skip") { const go = h("div", { class: "letsplay" }, "LET'S PLAY"); el.append(go); impact(1); await wait(1100, run); }
    }
    await cardHide(run); blur(false);
  }

  async function countdownCard(r, n, run) {
    const [t, s] = why.get(r.id) || ["BIG POINT", ""];
    blur(true); whoosh(0.5); ticker.className = "st-ticker"; bugEl.className = "st-bug";
    cardShow(h("div", { class: "cd" }, h("div", { class: "num" }, `#${n}`), h("div", { class: "ttl" }, t), h("div", { class: "s" }, s),
      h("div", { class: "rn" }, `RALLY ${r.id + 1}`)), "dark");
    await wait(2300, run); await cardHide(run); blur(false);
  }

  async function playRally(r, run, label) {
    const sh = feat.get(r.id).sh;
    const big = sh.filter((s, i) => (vs(s) || 0) >= 75 || OVERHEAD.has(s.shot) || i === sh.length - 1).map((s) => s.frame);
    const start = Math.max(f0, (r.serve_frame ?? r.start_frame) - Math.round(1.0 * fps)), endF = r.end_frame + Math.round(0.3 * fps);
    await seekTo(start, run);
    bug(r, false, label); tag.className = "st-tag"; tickKey = null;
    video.playbackRate = 1; if (!paused) await video.play().catch(() => {});
    const res = await until(() => {
      const f = curF();
      if (!paused) { const near = big.some((b) => f >= b - 0.25 * fps && f <= b + 0.55 * fps), want = near ? 0.5 : 1;
        if (Math.abs(video.playbackRate - want) > 1e-3) { video.playbackRate = want; tag.textContent = "SLOW MOTION"; tag.className = `st-tag${near ? " on" : ""}`; } }
      const s = [...sh].reverse().find((x) => x.frame <= f && f - x.frame < 2.2 * fps); if (s) showTicker(s); else if (ticker.classList.contains("on") && !sh.some((x) => x.frame <= f)) ticker.className = "st-ticker";
      return f >= endF || video.ended;
    }, run);
    video.pause(); video.playbackRate = 1; tag.className = "st-tag";
    return res;
  }

  async function pointCard(r, run) {
    const F = feat.get(r.id), sh = F.sh, last = sh[sh.length - 1], w = r.winner;
    const scB = parseScore(r.score_before), scA = parseScore(r.score_after);
    const d0 = getFrame(r.serve_frame ?? r.start_frame)?.w || {}, d1 = getFrame(r.end_frame)?.w || {};
    const run_m = Math.max(0, ...m.players.map((p) => (d1[p]?.[3] ?? 0) - (d0[p]?.[3] ?? 0)).filter((v) => v < 300));
    const finisher = last && w ? (last.team === w ? ["WINNER", `${pn(last.player)} · ${SHOT[last.shot] || last.shot}`] : ["FORCED", `${pn(last.player)} could not keep it in`]) : null;
    const slot = h("div", { class: "r3d" }), court = fromHTML(courtSvg(rallyChain(sh)));
    const wc = w ? TEAM[w] : "#9aa4b8";
    const el = h("div", { class: "pt", style: { "--wc": wc } },
      h("div", { class: "lft" },
        h("div", { class: "kick" }, "POINT"),
        h("div", { class: "who" }, w ? tn(w) : "UNDECIDED"),
        h("div", { class: "why" }, (REASON[r.reason] || r.reason || "").toUpperCase(), r.uncertain ? h("em", {}, "low confidence") : ""),
        h("div", { class: "score" }, h("span", {}, `${scB.pts[0]}-${scB.pts[1]}`), h("i", {}, "→"), h("b", {}, `${scA.pts[0]}-${scA.pts[1]}`),
          h("small", {}, `games ${scA.gm[0]}-${scA.gm[1]}`)),
        finisher ? h("div", { class: "fin" }, h("small", {}, finisher[0]), finisher[1]) : "",
        h("div", { class: "tiles" }, ...[[sh.length, "shots"], [`${(r.duration_s || 0).toFixed(1)}`, "seconds"], [F.top ? Math.round(F.top) : "–", "km/h top"],
          [F.glass, "glass"], [run_m ? Math.round(run_m) : "–", "m run (max)"]].map(([v, l], i) => h("div", { style: { animationDelay: `${0.5 + i * 0.08}s` } }, h("b", {}, v), h("span", {}, l)))),
        court),
      h("div", { class: "rgt" }, h("div", { class: "rl" }, h("span", { class: "rec" }), "INSTANT REPLAY", h("em", {}, "3D · 0.6×")), slot));
    blur(true); cardShow(el, "point"); stinger(true); ticker.className = "st-ticker"; tag.className = "st-tag";
    flash.className = "st-flash"; void flash.offsetWidth; flash.className = `st-flash on ${w || ""}`;
    bug(r, true);
    // instant 3D replay of the end of the rally
    await wait(350, run);
    slot.append(r3dHost);                       // one WebGL view, moved into each point card
    if (!r3d) r3d = new Replay3D(r3dHost, m, { view: "broadcast" });
    r3d.resume(); r3d.setView("broadcast"); r3d.orbit(0.9);
    const a = Math.max(r.serve_frame ?? r.start_frame, r.end_frame - Math.round(4 * fps)), b = r.end_frame + Math.round(0.4 * fps);
    let fr = a, lastT = performance.now(), done = false;
    const step = () => { if (done || !alive) return; const now = performance.now(); if (!paused) fr += ((now - lastT) / 1000) * fps * 0.6; lastT = now;
      if (fr > b) fr = a; r3d.update(Math.round(fr), getFrame); requestAnimationFrame(step); };
    step();
    try { await wait(Math.max(6000, ((b - a) / fps / 0.6) * 1000 + 600), run); }
    finally { done = true; r3d?.pause(); r3d?.orbit(0); }
    await cardHide(run); blur(false);
  }

  async function summary(run) {
    blur(true); video.pause();
    const pts = { A: 0, B: 0 }; for (const r of rallies) if (r.winner) pts[r.winner]++;
    const P = m.analytics.players || {};
    const top = (pid) => Math.max(0, ...m.shots.filter((s) => s.player === pid).map(vs).filter(Boolean));
    const score = (pid) => (P[pid]?.shots_total || 0) + 2 * (pts[pid[0]] || 0) + (P[pid]?.distance_m || 0) / 40 + top(pid) / 30;
    const mvp = [...m.players].sort((a, b) => score(b) - score(a))[0];
    const lead = pts.A === pts.B ? null : pts.A > pts.B ? "A" : "B";
    if (!photos[mvp]) { const fI = (rallies[0]?.serve_frame ?? f0) + Math.round(0.4 * fps); await seekTo(fI, run); photos[mvp] = crop(mvp, fI); }
    const duel = (label, va, vb, fmt = (v) => Math.round(v)) => { const tot = (va + vb) || 1;
      return h("div", { class: "duel" }, h("b", { class: "a" }, fmt(va)), h("div", { class: "mid" }, h("span", {}, label),
        h("div", { class: "bars" }, h("i", { class: "ba", style: { width: `${(100 * va) / tot}%` } }), h("i", { class: "bb", style: { width: `${(100 * vb) / tot}%` } }))), h("b", { class: "b" }, fmt(vb))); };
    const T = (k, t) => m.players.filter((p) => p[0] === t).reduce((s, p) => s + (+P[p]?.[k] || 0), 0);
    const topT = (t) => Math.max(0, ...m.shots.filter((s) => s.team === t).map(vs).filter(Boolean));
    const moments = countdown.length ? [...countdown].reverse() : rallies.slice(0, 3);
    const el = h("div", { class: "sum" },
      h("div", { class: "kick" }, "FULL TIME · THIS CLIP"),
      h("div", { class: "final" }, h("span", { class: "tA" }, tn("A")), h("b", { class: "A" }, pts.A), h("i", {}, "–"), h("b", { class: "B" }, pts.B), h("span", { class: "tB" }, tn("B"))),
      h("div", { class: "lead" }, lead ? `${tn(lead)} take the clip` : "all square"),
      h("div", { class: "grid" },
        h("div", { class: `mvp ${mvp[0]}` }, h("div", { class: "lbl" }, "PLAYER OF THE CLIP"), h("div", { class: "ph" }, photo(mvp) || ""),
          h("div", { class: "nm" }, pn(mvp)), h("div", { class: "kv" }, h("span", {}, h("b", {}, P[mvp]?.shots_total ?? "–"), "shots"),
            h("span", {}, h("b", {}, Math.round(top(mvp)) || "–"), "km/h top"), h("span", {}, h("b", {}, Math.round(P[mvp]?.distance_m || 0)), "m run"))),
        h("div", { class: "duels" }, h("div", { class: "lbl" }, "HEAD TO HEAD"),
          duel("POINTS", pts.A, pts.B), duel("SHOTS", T("shots_total", "A"), T("shots_total", "B")), duel("DISTANCE RUN · M", T("distance_m", "A"), T("distance_m", "B")),
          duel("FASTEST SHOT · KM/H", topT("A"), topT("B")), duel("SPRINTS", T("sprints", "A"), T("sprints", "B"))),
        h("div", { class: "moments" }, h("div", { class: "lbl" }, "TOP MOMENTS"),
          ...moments.map((r, i) => h("button", { class: "mo", onclick: () => playOne(r) }, h("b", {}, `#${i + 1}`),
            h("div", {}, h("span", {}, (why.get(r.id) || ["RALLY"])[0]), h("small", {}, `rally ${r.id + 1} · ${(why.get(r.id) || ["", ""])[1]}`)), h("em", {}, "▶"))))),
      h("div", { class: "acts" }, h("button", { class: "primary", onclick: () => start("highlights", false) }, "▶ Replay highlights"),
        h("button", { onclick: () => start("full", false) }, "Watch every rally"), h("a", { class: "btn", href: `#/m/${mid}` }, "Open the analyst dashboard")));
    cardShow(el, "dark summary"); stinger(true);
    bugEl.className = "st-bug"; ticker.className = "st-ticker";
  }

  // ---------- director
  async function director(run, withIntro) {
    try {
      if (withIntro) await intro(run);
      for (idx = Math.max(0, idx); idx < list.length; idx++) {
        progress();
        const r = list[idx];
        if (mode === "highlights") await countdownCard(r, list.length - idx, run);
        const res = await playRally(r, run, mode === "highlights" ? `#${list.length - idx} · ${(why.get(r.id) || ["RALLY"])[0]}` : "");
        if (res !== "skip") await pointCard(r, run);
      }
      idx = list.length; progress();
      await summary(run);
    } catch (e) { if (!(e instanceof Cancel)) { console.error(e); toast(String(e.message || e)); } }
  }
  function start(md, withIntro, from = 0) {
    mode = md; list = md === "highlights" ? countdown : rallies; idx = from; runId++; skipFlag = false; paused = false;
    card.className = "st-card"; card.innerHTML = ""; blur(false); renderCtl();
    director(runId, withIntro);
  }
  function jumpTo(i) { idx = i; runId++; skipFlag = false; card.className = "st-card"; card.innerHTML = ""; blur(false); director(runId, false); }
  async function playOne(r) {
    const run = ++runId; card.className = "st-card"; card.innerHTML = ""; blur(false);
    try { const res = await playRally(r, run, `RALLY ${r.id + 1}`); if (res !== "skip") await pointCard(r, run); await summary(run); } catch (e) { if (!(e instanceof Cancel)) console.error(e); }
  }
  const togglePause = () => { paused = !paused; if (paused) video.pause(); else if (!card.classList.contains("on")) video.play().catch(() => {}); renderCtl(); };
  const exit = () => { location.hash = `#/m/${mid}`; };

  // ---------- controls (auto-hide)
  function renderCtl() {
    ctl.innerHTML = "";
    ctl.append(
      h("button", { title: "previous (←)", onclick: () => jumpTo(Math.max(0, idx - 1)) }, "⏮"),
      h("button", { class: "pp", title: "pause / play (space)", onclick: togglePause }, paused ? "▶" : "❚❚"),
      h("button", { title: "next (→)", onclick: () => (skipFlag = true) }, "⏭"),
      h("div", { class: "seg" }, ...[["highlights", `HIGHLIGHTS · ${countdown.length}`], ["full", `FULL MATCH · ${rallies.length}`]].map(([k, l]) =>
        h("button", { class: mode === k ? "on" : "", onclick: () => start(k, false) }, l))),
      h("button", { title: "sound (M)", onclick: () => { SFX.on = !SFX.on; video.muted = !SFX.on; renderCtl(); } }, SFX.on ? "🔊" : "🔇"),
      h("button", { title: "full screen (F)", onclick: () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen().catch(() => {})) }, "⛶"),
      h("button", { title: "exit (Esc)", onclick: exit }, "✕"));
  }
  let hideT = null;
  const wake = () => { st.classList.add("awake"); clearTimeout(hideT); hideT = setTimeout(() => st.classList.remove("awake"), 2500); };
  st.addEventListener("mousemove", wake);
  const onKey = (e) => {
    if (e.code === "Space") { e.preventDefault(); togglePause(); }
    else if (e.code === "ArrowRight") skipFlag = true;
    else if (e.code === "ArrowLeft") jumpTo(Math.max(0, idx - 1));
    else if (e.code === "KeyH") start(mode === "highlights" ? "full" : "highlights", false);
    else if (e.code === "KeyM") { SFX.on = !SFX.on; video.muted = !SFX.on; renderCtl(); }
    else if (e.code === "KeyF") document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen().catch(() => {});
    else if (e.code === "Escape" && !document.fullscreenElement) exit();
    wake();
  };
  window.addEventListener("keydown", onKey);
  window.__cleanup = () => { alive = false; runId++; video.pause(); window.removeEventListener("keydown", onKey); r3d?.dispose(); document.body.classList.remove("show"); };

  // ---------- start screen (the click also unlocks audio)
  const startFrame = (rallies[0]?.serve_frame ?? f0) + Math.round(0.4 * fps);
  seekTo(startFrame, runId).catch(() => {});
  blur(true);
  const mins = (ls) => Math.max(1, Math.round(ls.reduce((s, r) => s + (r.end_frame - r.start_frame) / fps + 7, 0) / 60));
  const go = (md) => { unlock(); document.documentElement.requestFullscreen?.().catch(() => {}); start(md, true); };
  cardShow(h("div", { class: "start" },
    h("div", { class: "brand" }, h("span", { class: "mk" }), h("span", {}, "COURTSENSE ", h("em", {}, "SHOWTIME"))),
    h("div", { class: "title" }, h("span", { class: "tA" }, tn("A")), h("i", {}, "VS"), h("span", { class: "tB" }, tn("B"))),
    h("div", { class: "sub" }, `${m.meta.name.replace(/_/g, " ")} · ${rallies.length} rallies · ${m.shots.length} shots`),
    h("div", { class: "choices" },
      h("button", { class: "big hl", onclick: () => go("highlights") }, h("b", {}, "▶ HIGHLIGHTS"), h("small", {}, `top ${countdown.length} rallies · ~${mins(countdown)} min`)),
      h("button", { class: "big", onclick: () => go("full") }, h("b", {}, "▶ FULL MATCH"), h("small", {}, `${rallies.length} rallies · ~${mins(rallies)} min`))),
    h("div", { class: "hint" }, "space pause · ← → previous / next · H switch programme · M sound · F full screen · Esc exit")), "dark");
  renderCtl(); wake();
}
