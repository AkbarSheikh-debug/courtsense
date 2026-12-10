// Tour overlay: fake cursor, captions, highlight ring, chapter cards and a pipeline explainer, drawn above the app.
// Every class is tz-prefixed so nothing collides with the app's own styles.
(() => {
  if (window.T) return;
  const css = `
  #tz *{box-sizing:border-box}
  #tz{position:fixed;inset:0;pointer-events:none;z-index:2147483646;font-family:Inter,"Segoe UI",system-ui,sans-serif;color:#eef3ff}
  #tz .tz-cursor{position:fixed;left:0;top:0;width:30px;height:30px;transform:translate(960px,700px);transition:transform .75s cubic-bezier(.65,0,.25,1),opacity .3s;z-index:5;filter:drop-shadow(0 3px 6px rgba(0,0,0,.6))}
  #tz .tz-rip{position:fixed;width:16px;height:16px;margin:-8px 0 0 -8px;border-radius:50%;border:3px solid #d9ff3d;animation:tzrip .7s ease-out forwards;z-index:4}
  @keyframes tzrip{from{transform:scale(.4);opacity:1}to{transform:scale(4.2);opacity:0}}
  #tz .tz-cap{position:fixed;left:50%;bottom:34px;transform:translate(-50%,30px);opacity:0;transition:all .5s cubic-bezier(.2,.8,.2,1);max-width:1240px;min-width:560px;
    background:linear-gradient(180deg,rgba(10,16,32,.93),rgba(6,10,22,.95));border:1px solid rgba(255,255,255,.12);border-radius:16px;padding:15px 28px 17px 32px;
    box-shadow:0 18px 50px rgba(0,0,0,.55),inset 0 1px 0 rgba(255,255,255,.06);backdrop-filter:blur(8px);z-index:3}
  #tz .tz-cap.tz-on{opacity:1;transform:translate(-50%,0)}
  #tz .tz-cap.tz-top{bottom:auto;top:26px}
  #tz .tz-cap:before{content:"";position:absolute;left:0;top:14px;bottom:14px;width:5px;border-radius:0 4px 4px 0;background:linear-gradient(#d9ff3d,#4fd1ff)}
  #tz .tz-capk{font-size:13px;letter-spacing:.22em;font-weight:800;color:#d9ff3d;text-transform:uppercase}
  #tz .tz-capt{font-size:25px;line-height:1.35;font-weight:600;margin-top:5px;color:#fff;white-space:nowrap}
  #tz .tz-spot{position:fixed;border:3px solid #d9ff3d;border-radius:14px;box-shadow:0 0 0 9999px rgba(3,6,14,.45),0 0 30px rgba(217,255,61,.55),inset 0 0 22px rgba(217,255,61,.18);
    opacity:0;transition:all .6s cubic-bezier(.65,0,.25,1);z-index:2}
  #tz .tz-spot.tz-on{opacity:1}
  #tz .tz-lb{position:absolute;left:-3px;top:-34px;background:#d9ff3d;color:#0a0f1d;font-weight:900;font-size:14px;letter-spacing:.12em;padding:5px 12px;border-radius:8px 8px 8px 0;white-space:nowrap}
  #tz .tz-card{position:fixed;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;opacity:0;transition:opacity .6s;z-index:6;
    background:radial-gradient(1200px 700px at 50% 45%,#13234a 0%,#070b18 62%,#03050c 100%)}
  #tz .tz-card.tz-on{opacity:1}
  #tz .tz-mesh{position:absolute;inset:0;background-image:linear-gradient(rgba(79,139,255,.08) 1px,transparent 1px),linear-gradient(90deg,rgba(79,139,255,.08) 1px,transparent 1px);background-size:60px 60px;
    -webkit-mask-image:radial-gradient(closest-side,#000,transparent);mask-image:radial-gradient(closest-side,#000,transparent)}
  #tz .tz-no{font-size:18px;font-weight:800;letter-spacing:.4em;color:#d9ff3d;opacity:0;transform:translateY(10px);transition:all .7s .15s;position:relative}
  #tz .tz-bt{font-size:104px;font-weight:900;font-style:italic;letter-spacing:-.01em;line-height:1.05;margin-top:18px;padding:0 20px;text-align:center;opacity:0;transform:translateY(24px);transition:all .8s .25s cubic-bezier(.2,.8,.2,1);
    background:linear-gradient(90deg,#fff 0%,#cfe0ff 60%,#d9ff3d 100%);-webkit-background-clip:text;background-clip:text;color:transparent;position:relative}
  #tz .tz-sub{font-size:27px;color:#9fb0d6;margin-top:22px;opacity:0;transform:translateY(16px);transition:all .8s .45s;text-align:center;max-width:1200px;line-height:1.4;position:relative}
  #tz .tz-bar{width:0;height:4px;border-radius:2px;margin-top:34px;background:linear-gradient(90deg,#4f8bff,#d9ff3d,#ff5470);transition:width 1.2s .5s cubic-bezier(.2,.8,.2,1);position:relative}
  #tz .tz-card.tz-on .tz-no,#tz .tz-card.tz-on .tz-bt,#tz .tz-card.tz-on .tz-sub{opacity:1;transform:none}
  #tz .tz-card.tz-on .tz-bar{width:460px}
  #tz .tz-logo{display:flex;align-items:center;gap:14px;font-size:22px;font-weight:800;letter-spacing:.45em;opacity:0;transition:opacity .8s .1s;margin-bottom:26px;position:relative}
  #tz .tz-card.tz-on .tz-logo{opacity:1}
  #tz .tz-logo i{width:18px;height:18px;border-radius:50%;background:#d9ff3d;box-shadow:0 0 18px #d9ff3d}
  #tz .tz-pipe{position:fixed;inset:0;opacity:0;transition:opacity .6s;z-index:6;background:radial-gradient(1300px 800px at 50% 40%,#101d3d 0%,#060a16 65%,#03050c 100%);
    display:flex;flex-direction:column;align-items:center;justify-content:center}
  #tz .tz-pipe.tz-on{opacity:1}
  #tz .tz-pipe h2{margin:0;font-size:58px;font-weight:900;font-style:italic;color:#fff;letter-spacing:0}
  #tz .tz-pipe h2 span{color:#d9ff3d}
  #tz .tz-psub{color:#8fa0c8;font-size:22px;margin-top:12px}
  #tz .tz-rows{margin-top:50px;display:grid;grid-template-columns:repeat(6,262px);gap:26px 22px}
  #tz .tz-n{position:relative;height:178px;border-radius:18px;padding:16px 18px;background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.08);
    transition:all .55s cubic-bezier(.2,.8,.2,1);opacity:.28;transform:scale(.96)}
  #tz .tz-n.tz-on{opacity:1;transform:none;background:linear-gradient(160deg,rgba(79,139,255,.22),rgba(10,18,40,.6));border-color:rgba(130,170,255,.55);box-shadow:0 10px 40px rgba(40,90,255,.25)}
  #tz .tz-n.tz-now{border-color:#d9ff3d;box-shadow:0 0 0 2px rgba(217,255,61,.4),0 10px 50px rgba(217,255,61,.28);transform:translateY(-6px)}
  #tz .tz-ix{font-size:13px;font-weight:800;color:#6f7ea3;letter-spacing:.18em}
  #tz .tz-n.tz-on .tz-ix{color:#d9ff3d}
  #tz .tz-ic{position:absolute;right:16px;top:12px;font-size:30px}
  #tz .tz-nm{font-size:26px;font-weight:900;margin-top:8px;color:#fff}
  #tz .tz-d{font-size:16px;color:#a9b6d6;margin-top:7px;line-height:1.35}
  #tz .tz-m{position:absolute;left:18px;bottom:14px;font-size:11.5px;font-weight:800;letter-spacing:.1em;color:#0a0f1d;background:#4fd1ff;border-radius:6px;padding:3px 8px}
  #tz .tz-m:empty{display:none}
  #tz .tz-flow{margin-top:46px;display:flex;gap:16px;align-items:center;font-size:21px;color:#8fa0c8;opacity:0;transform:translateY(12px);transition:all .8s}
  #tz .tz-flow.tz-on{opacity:1;transform:none}
  #tz .tz-flow b{color:#fff;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.14);padding:10px 18px;border-radius:12px}
  #tz .tz-flow b.tz-hl{color:#0a0f1d;background:#d9ff3d;border-color:#d9ff3d}
  `;
  const st = document.createElement("style"); st.textContent = css; document.head.append(st);
  const z = document.createElement("div"); z.id = "tz"; document.body.append(z);
  document.body.style.paddingBottom = "380px";  // room to scroll content clear of the caption
  z.innerHTML = `<div class="tz-spot"><span class="tz-lb"></span></div><div class="tz-cap"><div class="tz-capk"></div><div class="tz-capt"></div></div>
    <svg class="tz-cursor" viewBox="0 0 30 30"><path d="M5 3 L5 25 L11 19.5 L15.5 28 L19 26.3 L14.6 18 L22.5 18 Z" fill="#fff" stroke="#0a0f1d" stroke-width="1.8" stroke-linejoin="round"/></svg>`;
  const cur = z.querySelector(".tz-cursor"), cap = z.querySelector(".tz-cap"), spot = z.querySelector(".tz-spot");
  let cx = 960, cy = 700;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const find = (sel, text, idx = 0) => {
    let els = [...document.querySelectorAll(sel)].filter((e) => !z.contains(e));
    if (text) els = els.filter((e) => e.textContent.trim().toLowerCase().includes(text.toLowerCase()));
    els = els.filter((e) => e.getClientRects().length);
    return els[idx] || null;
  };
  const T = {
    find,
    async pt(sel, text, idx = 0, scroll = true) {
      const el = find(sel, text, idx); if (!el) return null;
      let r = el.getBoundingClientRect();
      if (scroll && !T.noscroll && (r.top < 60 || r.bottom > innerHeight - 150)) { el.scrollIntoView({ behavior: "smooth", block: "center" }); await sleep(900); r = el.getBoundingClientRect(); }
      return { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) };
    },
    move(x, y, ms = 750) { cur.style.transitionDuration = `${ms}ms, .3s`; cur.style.transform = `translate(${x - 5}px,${y - 3}px)`; cx = x; cy = y; },
    ripple() { const r = document.createElement("div"); r.className = "tz-rip"; r.style.left = cx + "px"; r.style.top = cy + "px"; z.append(r); setTimeout(() => r.remove(), 800); },
    cursor(on) { cur.style.opacity = on ? 1 : 0; },
    cap(k, t, pos = "") {
      const show = () => { cap.querySelector(".tz-capk").innerHTML = k; cap.querySelector(".tz-capt").innerHTML = t; cap.className = `tz-cap tz-on${pos ? " tz-" + pos : ""}`; };
      if (cap.classList.contains("tz-on")) { cap.classList.remove("tz-on"); setTimeout(show, 300); } else show();
    },
    uncap() { cap.classList.remove("tz-on"); },
    spot(sel, text, label = "", pad = 8, idx = 0) {
      const el = typeof sel === "string" ? find(sel, text, idx) : sel; if (!el) return false;
      const r = el.getBoundingClientRect();
      Object.assign(spot.style, { left: r.left - pad + "px", top: r.top - pad + "px", width: r.width + 2 * pad + "px", height: r.height + 2 * pad + "px" });
      const lb = spot.querySelector(".tz-lb"); lb.textContent = label; lb.style.display = label ? "" : "none";
      lb.style.top = r.top - pad < 40 ? "auto" : "-34px"; lb.style.bottom = r.top - pad < 40 ? "-34px" : "auto";
      spot.classList.add("tz-on"); return true;
    },
    unspot() { spot.classList.remove("tz-on"); },
    card(no, big, small, logo = false) {
      z.querySelectorAll(".tz-card").forEach((c) => c.remove());
      const c = document.createElement("div"); c.className = "tz-card";
      c.innerHTML = `<div class="tz-mesh"></div>${logo ? `<div class="tz-logo"><i></i>COURTSENSE</div>` : ""}${no ? `<div class="tz-no">${no}</div>` : ""}<div class="tz-bt">${big}</div><div class="tz-sub">${small}</div><div class="tz-bar"></div>`;
      z.append(c); void c.offsetWidth; c.classList.add("tz-on");
    },
    uncard() { z.querySelectorAll(".tz-card").forEach((c) => { c.classList.remove("tz-on"); setTimeout(() => c.remove(), 700); }); },
    pipe() {
      const S = [["INGEST", "🎞️", "decode the video, choose the analysed range", ""], ["CALIBRATE", "📐", "court keypoints → camera model: pixels ↔ metres", "AUTO + MANUAL"],
        ["PLAYERS", "🧍", "detect & track the four players on court", "YOLO"], ["BALL", "🎾", "find the ball in every frame from heatmaps", "TRACKNET"],
        ["EVENTS", "⚡", "hits, floor bounces, back & side glass", ""], ["BALL 3D", "🌐", "physics fit of each flight: height, speed, landing", "3D FIT"],
        ["POSE 3D", "🦴", "3D body pose & contact height per stroke", ""], ["MASKS", "✨", "pixel-accurate player silhouettes", "YOLO11-SEG"],
        ["RALLIES", "🏆", "strokes → rallies → points & score", "CLASSIFIER"], ["ANALYTICS", "📊", "distance, sprints, zones, formation", ""],
        ["BUNDLE", "📦", "one web-ready package per match", ""], ["RENDER", "🎬", "optional broadcast-style MP4", ""]];
      z.querySelectorAll(".tz-pipe").forEach((c) => c.remove());
      const p = document.createElement("div"); p.className = "tz-pipe";
      p.innerHTML = `<h2>How it <span>works</span></h2><div class="tz-psub">one fixed camera in → a fully measured match out · 12 cached stages</div>
        <div class="tz-rows">${S.map(([n, ic, d, m], i) => `<div class="tz-n"><div class="tz-ix">STAGE ${String(i + 1).padStart(2, "0")}</div><div class="tz-ic">${ic}</div><div class="tz-nm">${n}</div><div class="tz-d">${d}</div><div class="tz-m">${m}</div></div>`).join("")}</div>
        <div class="tz-flow"><b>match video</b>→<b>12 stages</b>→<b>broadcast view</b>→<b>analysis tabs</b>→<b class="tz-hl">SHOWTIME</b></div>`;
      z.append(p); void p.offsetWidth; p.classList.add("tz-on");
    },
    pipeTo(n) { z.querySelectorAll(".tz-pipe .tz-n").forEach((e, i) => { e.classList.toggle("tz-on", i < n); e.classList.toggle("tz-now", i === n - 1); }); },
    pipeFlow() { z.querySelector(".tz-pipe .tz-flow")?.classList.add("tz-on"); z.querySelectorAll(".tz-pipe .tz-n").forEach((e) => e.classList.remove("tz-now")); },
    unpipe() { z.querySelectorAll(".tz-pipe").forEach((c) => { c.classList.remove("tz-on"); setTimeout(() => c.remove(), 700); }); },
    async scrollTo(y, ms = 900) { window.scrollTo({ top: y, behavior: "smooth" }); await sleep(ms); },
    async scrollEl(sel, text, block = "start", off = 0) { const el = find(sel, text); if (!el) return false; const r = el.getBoundingClientRect();
      window.scrollTo({ top: scrollY + r.top - off, behavior: "smooth" }); await sleep(1000); return true; },
  };
  window.T = T;
})();
